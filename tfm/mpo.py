import math
import torch
import torch.nn as nn


class MPOLinear(nn.Module):
    """nn.Linear replacement: W as an MPO with cores (r_{k-1}, o_k, i_k, r_k)."""

    def __init__(self, cores, out_factors, in_factors, bias=None):
        super().__init__()
        assert len(cores) == len(out_factors) == len(in_factors)  # number of cores equals number of in and out factors
        assert cores[0].shape[0] == 1 and cores[-1].shape[-1] == 1. # first and last cores have bond dimension 1 on their respective edges
        for k, c in enumerate(cores):
            assert c.shape[1:3] == (out_factors[k], in_factors[k]), f"core {k}: {tuple(c.shape)}" # each core's outputs and inputs match the correspondinf factors
            assert k == 0 or c.shape[0] == cores[k - 1].shape[-1], f"bond {k - 1} mismatch" # the right bond dimension of the current edge corresponds to the left bond of the consecutive core

        self.out_factors, self.in_factors = list(out_factors), list(in_factors)
        self.cores = nn.ParameterList(nn.Parameter(c) for c in cores)
        self.bias = None if bias is None else nn.Parameter(bias)
        self.mode = "dense"  # "dense" | "sweep" | "split" | "einsum"
        self.spectra, self.trunc_errs = None, None  # per-bond S and discarded ||S[q:]||, set by SVD

    # ---------- construction ----------

    @classmethod
    def from_linear(cls, linear, out_factors, in_factors, *, max_bond=None, rel_err=None, ranks=None,
                    svd_dtype=torch.float64): 
        """TT-SVD of linear.weight; the most restrictive of max_bond / rel_err / ranks wins."""
        W = linear.weight.detach()
        cores, spectra, errs = cls.tt_svd(W.to(svd_dtype), out_factors, in_factors,
                                          max_bond=max_bond, rel_err=rel_err, ranks=ranks)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        m = cls([c.to(W.dtype, copy=True) for c in cores], out_factors, in_factors, bias)  # d=1: never a view of W
        m.spectra, m.trunc_errs = spectra, errs
        return m

    @staticmethod
    def tt_svd(W, out_factors, in_factors, *, max_bond=None, rel_err=None, ranks=None):
        """W (out, in) -> MPO cores (r_{k-1}, o_k, i_k, r_k), left-canonical; plus per-bond S and discarded ||S[q:]||."""
        o, i, d = list(out_factors), list(in_factors), len(out_factors)
        assert W.shape == (math.prod(o), math.prod(i))
        # (o1..od, i1..id) -> (o1, i1, o2, i2, ...): each core owns one (o_k, i_k) pair
        rest = W.reshape(*o, *i).permute(*[j for k in range(d) for j in (k, d + k)])
        delta = MPOLinear._delta(torch.linalg.norm(W), rel_err, d)
        cores, spectra, errs, r = [], [], [], 1
        for k in range(d - 1):
            U, S, Vh = torch.linalg.svd(rest.reshape(r * o[k] * i[k], -1), full_matrices=False) # SVD thin
            q = MPOLinear._rank(S, k, max_bond, delta, ranks)
            spectra.append(S); errs.append(torch.linalg.norm(S[q:]))
            cores.append(U[:, :q].reshape(r, o[k], i[k], q))
            rest, r = S[:q, None] * Vh[:q], q  # norm moves right: left-canonical cores
        cores.append(rest.reshape(r, o[-1], i[-1], 1))
        return cores, spectra, errs

    @classmethod
    def empty(cls, out_factors, in_factors, bond_dims, bias=True):
        """Right shapes, zero values: build this, then load_state_dict(checkpoint)."""
        r = [1, *bond_dims, 1]
        cores = [torch.zeros(r[k], o, i, r[k + 1]) for k, (o, i) in enumerate(zip(out_factors, in_factors))]
        return cls(cores, out_factors, in_factors, torch.zeros(math.prod(out_factors)) if bias else None)

    @staticmethod
    def _delta(norm, rel_err, d):
        # Oseledets: per-bond budget so that ||W - W_hat||_F <= rel_err * ||W||_F
        return None if rel_err is None else rel_err * norm / math.sqrt(d - 1)

    @staticmethod
    def _rank(S, k, max_bond, delta, ranks):
        q = S.numel()
        if delta is not None:  # tail[j] = ||S[j:]||; keep until the dropped tail fits in delta
            tail = S.flip(0).pow(2).cumsum(0).flip(0).sqrt() 
            q = max(1, int((tail > delta).sum()))
        if max_bond is not None:
            q = min(q, max_bond)
        if ranks is not None:
            q = min(q, ranks[k])
        return q

    # ---------- diagnostics ----------

    @property
    def bond_dims(self):
        return [c.shape[-1] for c in self.cores[:-1]]

    @property
    def n_params(self):
        """Core parameters only (no bias): the number to report."""
        return sum(c.numel() for c in self.cores)

    @property
    def compression(self):
        return math.prod(self.out_factors) * math.prod(self.in_factors) / self.n_params

    def extra_repr(self):
        return f"out={self.out_factors}, in={self.in_factors}, bonds={self.bond_dims}, mode={self.mode}"

    # ---------- gauge and re-truncation (after healing) ----------

    @torch.no_grad()
    def canonicalize(self, center):
        """QR sweeps: cores left of `center` left-orthonormal, right of it right-orthonormal. W unchanged."""
        cs = [c.detach().clone() for c in self.cores]
        for j in range(center):
            Q, R = torch.linalg.qr(cs[j].reshape(-1, cs[j].shape[-1]))
            cs[j] = Q.reshape(*cs[j].shape[:3], -1)
            cs[j + 1] = torch.tensordot(R, cs[j + 1], dims=([1], [0]))
        for j in range(len(cs) - 1, center, -1):
            Q, R = torch.linalg.qr(cs[j].reshape(cs[j].shape[0], -1).T)
            cs[j] = Q.T.reshape(-1, *cs[j].shape[1:])
            cs[j - 1] = torch.tensordot(cs[j - 1], R.T, dims=([-1], [0]))
        self._set_cores(cs)

    @torch.no_grad()
    def truncate(self, *, max_bond=None, rel_err=None, ranks=None):
        """TT rounding: right-canonicalize, then a left-to-right SVD sweep. Re-create the optimizer after."""
        self.canonicalize(0)
        cs = [c.detach().clone() for c in self.cores]
        delta = self._delta(torch.linalg.norm(cs[0]), rel_err, len(cs))  # ||W|| sits in the center core
        spectra, errs = [], []
        for k in range(len(cs) - 1):
            r, o, i, _ = cs[k].shape
            U, S, Vh = torch.linalg.svd(cs[k].reshape(r * o * i, -1), full_matrices=False)
            q = self._rank(S, k, max_bond, delta, ranks)
            spectra.append(S); errs.append(torch.linalg.norm(S[q:]))
            cs[k] = U[:, :q].reshape(r, o, i, q)
            cs[k + 1] = torch.tensordot(S[:q, None] * Vh[:q], cs[k + 1], dims=([1], [0]))
        self._set_cores(cs)
        self.spectra, self.trunc_errs = spectra, errs

    def _set_cores(self, cs):
        dev = self.cores[0].device
        self.cores = nn.ParameterList(nn.Parameter(c.to(dev)) for c in cs)

    # ---------- forward ----------

    def forward(self, x):
        assert x.shape[-1] == math.prod(self.in_factors), f"expected {math.prod(self.in_factors)} features, got {x.shape[-1]}"
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        if self.mode == "dense":
            y = x @ self.to_dense().T
        elif self.mode == "sweep":
            y = self._sweep(x)
        elif self.mode == "split":
            y = self._split(x)
        elif self.mode == "einsum":
            y = self._einsum(x)
        else:
            raise ValueError(f"unknown mode {self.mode!r}")
        y = y.reshape(*lead, math.prod(self.out_factors))  # explicit sizes: -1 is ambiguous on an empty batch
        return y if self.bias is None else y + self.bias

    @staticmethod
    def _merge(cores):
        """Contract consecutive cores -> (r_left, o_1..o_n, i_1..i_n, r_right)."""
        T = cores[0]
        for c in cores[1:]:
            T = torch.tensordot(T, c, dims=([-1], [0]))
        n = len(cores)  # T axes: r_left, o1, i1, ..., on, in, r_right
        return T.permute(0, *range(1, 2 * n + 1, 2), *range(2, 2 * n + 1, 2), 2 * n + 1)

    def to_dense(self):
        """W (out, in) from the cores; differentiable."""
        return self._merge(list(self.cores)).reshape(math.prod(self.out_factors), -1)

    def _sweep(self, x):
        """x through the cores one by one; W is never built."""
        t = x.reshape(x.shape[0], 1, 1, x.shape[1])  # (batch, outputs done, bond, inputs left)
        for core, ik in zip(self.cores, self.in_factors):
            b, p, r, s = t.shape
            t = torch.einsum("bpris,roiq->bpoqs", t.reshape(b, p, r, ik, s // ik), core)
            t = t.reshape(b, p * core.shape[1], core.shape[3], s // ik)
        return t.flatten(1)

    def _split(self, x):
        """Cut at the middle bond: build both halves (batch-free), then x passes through two products."""
        m = len(self.cores) // 2
        if m == 0:  # d=1: no bond to cut, the single core is W
            return x @ self.to_dense().T
        OL, IL = math.prod(self.out_factors[:m]), math.prod(self.in_factors[:m])
        OR, IR = math.prod(self.out_factors[m:]), math.prod(self.in_factors[m:])
        cs = list(self.cores)  # slicing the ParameterList would re-wrap the cores as new leaves
        L = self._merge(cs[:m]).reshape(OL, IL, -1)
        R = self._merge(cs[m:]).reshape(-1, OR, IR)
        t = torch.einsum("blr,cpr->blcp", x.reshape(-1, IL, IR), R)  # (batch, I_L, chi, O_R)
        return torch.einsum("blcp,qlc->bqp", t, L).flatten(1)

    def _einsum(self, x):
        """Whole network in one einsum; opt_einsum picks the order from the actual sizes."""
        d = len(self.cores)
        B, O, I, R = 0, list(range(1, d + 1)), list(range(d + 1, 2 * d + 1)), list(range(2 * d + 1, 3 * d + 2))
        ops = [x.reshape(-1, *self.in_factors), [B, *I]]
        for k, c in enumerate(self.cores):
            ops += [c, [R[k], O[k], I[k], R[k + 1]]]
        return torch.einsum(*ops, [B, *O]).flatten(1)