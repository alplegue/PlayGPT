import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from tfm.mpo import MPOLinear

MODES = ["dense", "sweep", "split", "einsum"]
SHAPES = [  # (out_factors, in_factors)
    ([4, 8], [8, 4]),              # d=2, square
    ([2, 3, 4], [4, 3, 2]),        # d=3, unequal factors
    ([2, 3, 2], [5, 2, 3]),        # d=3, out != in
    ([2, 2, 2, 2], [3, 2, 2, 2]),  # d=4
    ([1, 4, 3], [2, 1, 5]),        # factors equal to 1
]
SINGLE = ([6], [5])  # d=1: the only core is W itself
TIGHT = dict(rtol=1e-10, atol=1e-10)  # float64 identities


# ---------- helpers ----------

def make_linear(out_f, in_f, bias=True, dtype=torch.float64):
    return nn.Linear(math.prod(in_f), math.prod(out_f), bias=bias, dtype=dtype)


def random_mpo(out_f, in_f, bonds, bias=True, dtype=torch.float64):
    r = [1, *bonds, 1]
    cores = [torch.randn(r[k], o, i, r[k + 1], dtype=dtype) for k, (o, i) in enumerate(zip(out_f, in_f))]
    return MPOLinear(cores, out_f, in_f, torch.randn(math.prod(out_f), dtype=dtype) if bias else None)


def full_ranks(out_f, in_f):
    """Largest bond each cut allows: min(size left of the cut, size right of it)."""
    n = [o * i for o, i in zip(out_f, in_f)]
    return [min(math.prod(n[:k + 1]), math.prod(n[k + 1:])) for k in range(len(n) - 1)]


def capped_ranks(out_f, in_f, caps):
    """Bonds TT-SVD reaches with per-bond caps: each is also limited by the matrix SVD'd at that step."""
    n, q, bonds = [o * i for o, i in zip(out_f, in_f)], 1, []
    for k, cap in enumerate(caps):
        q = min(cap, q * n[k], math.prod(n[k + 1:]))
        bonds.append(q)
    return bonds


def unfolding(W, out_f, in_f, k):
    """W as a matrix: rows (o_1..o_k, i_1..i_k), columns the rest. Its SVD is the exact spectrum of bond k."""
    Ol, Il = math.prod(out_f[:k + 1]), math.prod(in_f[:k + 1])
    return W.reshape(Ol, -1, Il, W.shape[1] // Il).permute(0, 2, 1, 3).reshape(Ol * Il, -1)


def fro(A):
    return torch.linalg.norm(A).item()


def discarded(m):
    return math.sqrt(sum(e.item() ** 2 for e in m.trunc_errs))


def is_left_orth(c):
    M = c.detach().reshape(-1, c.shape[-1])
    return torch.allclose(M.T @ M, torch.eye(M.shape[1], dtype=M.dtype), atol=1e-10)


def is_right_orth(c):
    M = c.detach().reshape(c.shape[0], -1)
    return torch.allclose(M @ M.T, torch.eye(M.shape[0], dtype=M.dtype), atol=1e-10)


def check_rel_err(m, W, rel_err):
    """Oseledets contract: ||W - W_hat|| <= rel_err ||W||, and no bond could be one smaller."""
    assert fro(W - m.to_dense()) <= rel_err * fro(W) + 1e-12
    delta = rel_err * fro(W) / math.sqrt(len(m.cores) - 1)
    for S, q in zip(m.spectra, m.bond_dims):
        assert fro(S[q:]) <= delta + 1e-12
        assert q == 1 or fro(S[q - 1:]) > delta


# ---------- __init__ ----------

def test_init_defaults():
    m = random_mpo([2, 3], [4, 5], [6], bias=False)
    assert m.mode == "dense"
    assert m.bias is None
    assert m.spectra is None and m.trunc_errs is None
    assert [n for n, _ in m.named_parameters()] == ["cores.0", "cores.1"]
    assert all(isinstance(c, nn.Parameter) and c.requires_grad for c in m.cores)


def test_init_registers_bias():
    m = random_mpo([2, 3], [4, 5], [6])
    assert sorted(n for n, _ in m.named_parameters()) == ["bias", "cores.0", "cores.1"]
    assert isinstance(m.bias, nn.Parameter)


@pytest.mark.parametrize("shapes, out_f, in_f", [
    ([(1, 2, 4, 3), (3, 3, 5, 1)], [2, 3, 4], [4, 5, 1]),  # more factors than cores
    ([(2, 2, 4, 3), (3, 3, 5, 1)], [2, 3], [4, 5]),        # left boundary bond != 1
    ([(1, 2, 4, 3), (3, 3, 5, 2)], [2, 3], [4, 5]),        # right boundary bond != 1
    ([(1, 2, 4, 3), (3, 3, 5, 1)], [3, 2], [4, 5]),        # out factor != core
    ([(1, 2, 4, 3), (3, 3, 5, 1)], [2, 3], [5, 4]),        # in factor != core
    ([(1, 2, 4, 3), (4, 3, 5, 1)], [2, 3], [4, 5]),        # bond mismatch between cores
])
def test_init_rejects_inconsistent_cores(shapes, out_f, in_f):
    with pytest.raises(AssertionError):
        MPOLinear([torch.zeros(s) for s in shapes], out_f, in_f)


# ---------- from_linear ----------

@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("out_f, in_f", [SINGLE, *SHAPES])
def test_from_linear_exact_without_limits(out_f, in_f, bias):
    lin = make_linear(out_f, in_f, bias)
    m = MPOLinear.from_linear(lin, out_f, in_f)
    torch.testing.assert_close(m.to_dense(), lin.weight.detach(), **TIGHT)
    assert m.bond_dims == full_ranks(out_f, in_f)
    assert len(m.spectra) == len(m.trunc_errs) == len(out_f) - 1
    assert all(e < 1e-10 for e in m.trunc_errs)
    if bias:
        torch.testing.assert_close(m.bias.detach(), lin.bias.detach())
    else:
        assert m.bias is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_from_linear_keeps_weight_dtype(dtype):
    out_f, in_f = SHAPES[1]
    lin = make_linear(out_f, in_f, dtype=dtype)
    m = MPOLinear.from_linear(lin, out_f, in_f)
    assert all(c.dtype == dtype for c in m.cores) and m.bias.dtype == dtype
    assert all(S.dtype == torch.float64 for S in m.spectra)  # SVD ran in svd_dtype
    torch.testing.assert_close(m.to_dense(), lin.weight.detach())


def test_from_linear_svd_dtype():
    out_f, in_f = SHAPES[1]
    lin = make_linear(out_f, in_f, dtype=torch.float32)
    m = MPOLinear.from_linear(lin, out_f, in_f, svd_dtype=torch.float32)
    assert all(S.dtype == torch.float32 for S in m.spectra)
    torch.testing.assert_close(m.to_dense(), lin.weight.detach(), rtol=1e-5, atol=1e-5)


def test_from_linear_bias_is_a_copy():
    out_f, in_f = SHAPES[0]
    lin = make_linear(out_f, in_f)
    m = MPOLinear.from_linear(lin, out_f, in_f)
    before = m.bias.detach().clone()
    with torch.no_grad():
        lin.bias.add_(1.0)
    torch.testing.assert_close(m.bias.detach(), before)


@pytest.mark.parametrize("out_f, in_f", [SINGLE, *SHAPES])
def test_from_linear_cores_do_not_alias_linear(out_f, in_f):
    lin = make_linear(out_f, in_f)  # float64 = default svd_dtype: .to() makes no copy
    W = lin.weight.detach().clone()
    m = MPOLinear.from_linear(lin, out_f, in_f)
    with torch.no_grad():
        for c in m.cores:
            c.zero_()
    torch.testing.assert_close(lin.weight.detach(), W, rtol=0, atol=0)


@pytest.mark.parametrize("out_f, in_f", [([4, 8], [8, 3]), ([4, 7], [8, 4])])
def test_from_linear_rejects_wrong_factorization(out_f, in_f):
    with pytest.raises(AssertionError):
        MPOLinear.from_linear(nn.Linear(32, 32), out_f, in_f)


@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_cores_are_left_canonical(out_f, in_f):
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=3)
    assert all(is_left_orth(c) for c in m.cores[:-1])
    assert fro(m.cores[-1]) == pytest.approx(fro(m.to_dense()))  # the whole norm sits in the last core


@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_spectra_are_svds_of_unfoldings(out_f, in_f):
    lin = make_linear(out_f, in_f)
    m = MPOLinear.from_linear(lin, out_f, in_f)
    for k, S in enumerate(m.spectra):
        ref = torch.linalg.svdvals(unfolding(lin.weight.detach(), out_f, in_f, k))
        torch.testing.assert_close(S, ref, **TIGHT)


LIMITS = [dict(max_bond=1), dict(max_bond=3), dict(rel_err=0.3), dict(rel_err=0.8)]


@pytest.mark.parametrize("kw", LIMITS)
@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_error_is_norm_of_discarded_tails(out_f, in_f, kw):
    # left-canonical cores make the dropped pieces orthogonal: ||W - W_hat||^2 = sum_k ||S_k[q_k:]||^2
    lin = make_linear(out_f, in_f)
    m = MPOLinear.from_linear(lin, out_f, in_f, **kw)
    assert fro(lin.weight.detach() - m.to_dense()) == pytest.approx(discarded(m), rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_trunc_errs_are_spectrum_tails(out_f, in_f):
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=2)
    for S, q, e in zip(m.spectra, m.bond_dims, m.trunc_errs):
        assert torch.all(S[:-1] >= S[1:])
        assert e.item() == pytest.approx(fro(S[q:]))


@pytest.mark.parametrize("rel_err", [0.0, 0.05, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_rel_err(out_f, in_f, rel_err):
    lin = make_linear(out_f, in_f)
    check_rel_err(MPOLinear.from_linear(lin, out_f, in_f, rel_err=rel_err), lin.weight.detach(), rel_err)


@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_huge_rel_err_keeps_one(out_f, in_f):
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, rel_err=10.0)
    assert m.bond_dims == [1] * (len(out_f) - 1)


@pytest.mark.parametrize("max_bond", [1, 2, 5, 1000])
@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_max_bond(out_f, in_f, max_bond):
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=max_bond)
    assert m.bond_dims == [min(r, max_bond) for r in full_ranks(out_f, in_f)]


@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_from_linear_ranks(out_f, in_f):
    ranks = [2 if k % 2 == 0 else 1000 for k in range(len(out_f) - 1)]  # a tight cap, then a loose one
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, ranks=ranks)
    assert m.bond_dims == capped_ranks(out_f, in_f, ranks)


def test_from_linear_most_restrictive_limit_wins():
    out_f, in_f = SHAPES[3]  # full bonds [6, 16, 4]
    lin = make_linear(out_f, in_f)
    assert MPOLinear.from_linear(lin, out_f, in_f, max_bond=5, ranks=[6, 3, 6]).bond_dims == [5, 3, 4]
    by_err = MPOLinear.from_linear(lin, out_f, in_f, rel_err=0.3)
    both = MPOLinear.from_linear(lin, out_f, in_f, rel_err=0.3, max_bond=2)
    assert both.bond_dims[0] == min(by_err.bond_dims[0], 2)
    assert all(b <= 2 for b in both.bond_dims)


@pytest.mark.parametrize("bonds", [[1, 1], [3, 5], [5, 3], [16, 16]])
def test_from_linear_recovers_exact_tt_ranks(bonds):
    out_f = in_f = [4, 4, 4]
    W = random_mpo(out_f, in_f, bonds).to_dense().detach()
    lin = make_linear(out_f, in_f)
    with torch.no_grad():
        lin.weight.copy_(W)
    m = MPOLinear.from_linear(lin, out_f, in_f, rel_err=1e-10)
    assert m.bond_dims == bonds
    torch.testing.assert_close(m.to_dense(), W, **TIGHT)


# ---------- empty / checkpoints ----------

def test_empty_shapes():
    m = MPOLinear.empty([2, 3, 2], [5, 2, 3], [5, 7])  # out=12 != in=30
    assert [tuple(c.shape) for c in m.cores] == [(1, 2, 5, 5), (5, 3, 2, 7), (7, 2, 3, 1)]
    assert all(torch.count_nonzero(c) == 0 for c in m.cores)
    assert m.bias.shape == (12,) and torch.count_nonzero(m.bias) == 0
    assert MPOLinear.empty([2, 3, 2], [5, 2, 3], [5, 7], bias=False).bias is None


@pytest.mark.parametrize("bias", [True, False])
def test_checkpoint_roundtrip_through_empty(bias, tmp_path):
    out_f, in_f = SHAPES[2]
    m = MPOLinear.from_linear(make_linear(out_f, in_f, bias, dtype=torch.float32), out_f, in_f)
    m.truncate(max_bond=3)
    torch.save(m.state_dict(), tmp_path / "mpo.pt")
    clone = MPOLinear.empty(out_f, in_f, m.bond_dims, bias=bias)
    clone.load_state_dict(torch.load(tmp_path / "mpo.pt"))  # strict: same keys and shapes
    x = torch.randn(5, 30)
    torch.testing.assert_close(clone(x), m(x), rtol=0, atol=0)


# ---------- _delta / _rank ----------

def test_delta():
    assert MPOLinear._delta(2.0, None, 5) is None
    assert MPOLinear._delta(2.0, 0.1, 5) == pytest.approx(0.1)  # 0.1 * 2 / sqrt(4)


S4 = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)  # tails ||S[j:]||: sqrt30, sqrt14, sqrt5, 1


@pytest.mark.parametrize("kw, q", [
    (dict(), 4),                                     # no limit: keep all
    (dict(delta=0.99), 4),                           # dropping S[3:] costs 1 > 0.99
    (dict(delta=1.0), 3),                            # cost 1 <= 1: the bound is inclusive
    (dict(delta=2.3), 2),                            # sqrt(5) = 2.236 fits
    (dict(delta=100.0), 1),                          # everything fits, but keep at least 1
    (dict(max_bond=2), 2),
    (dict(max_bond=10), 4),
    (dict(ranks=[1, 3]), 1),                         # k=0 reads ranks[0]
    (dict(delta=1.0, max_bond=2), 2),                # most restrictive wins
    (dict(delta=2.3, max_bond=3, ranks=[3, 3]), 2),
])
def test_rank(kw, q):
    assert MPOLinear._rank(S4, 0, **(dict(max_bond=None, delta=None, ranks=None) | kw)) == q


def test_rank_reads_ranks_at_bond_k():
    assert MPOLinear._rank(S4, 1, None, None, [1, 3]) == 3


def test_rank_zero_delta_drops_exact_zeros():
    assert MPOLinear._rank(torch.tensor([3.0, 0.0, 0.0]), 0, None, 0.0, None) == 1


# ---------- diagnostics ----------

def test_diagnostics_by_hand():
    m = random_mpo([2, 3], [4, 5], [6])  # cores (1,2,4,6) and (6,3,5,1)
    assert m.bond_dims == [6]
    assert m.n_params == 48 + 90  # bias not counted
    assert m.compression == pytest.approx(6 * 20 / 138)
    m.mode = "sweep"
    assert "out=[2, 3], in=[4, 5], bonds=[6], mode=sweep" in repr(m)


# ---------- canonicalize ----------

OVERSIZED = ([2, 3, 2], [2, 2, 3], [9, 9])  # full bonds are [4, 6]: QR has to shrink


@pytest.mark.parametrize("center", [0, 1, 2])
def test_canonicalize_keeps_W_and_sets_gauge(center):
    out_f, in_f, bonds = OVERSIZED
    m = random_mpo(out_f, in_f, bonds)
    W = m.to_dense().detach().clone()
    m.canonicalize(center)
    torch.testing.assert_close(m.to_dense(), W, **TIGHT)
    assert all(is_left_orth(c) for c in m.cores[:center])
    assert all(is_right_orth(c) for c in m.cores[center + 1:])
    assert fro(m.cores[center]) == pytest.approx(fro(W))  # the whole norm sits in the center
    assert all(b <= b0 for b, b0 in zip(m.bond_dims, bonds))


@pytest.mark.parametrize("center", [0, 1, 2, 3])
def test_canonicalize_keeps_minimal_bonds(center):
    out_f, in_f = SHAPES[3]
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=3)
    bonds = m.bond_dims
    m.canonicalize(center)
    assert m.bond_dims == bonds


# ---------- truncate ----------

@pytest.mark.parametrize("out_f, in_f, bonds", [OVERSIZED, ([4, 8], [8, 4], [40]), ([2, 2, 2, 2], [3, 2, 2, 2], [7, 7, 7])])
def test_truncate_without_limits_keeps_W(out_f, in_f, bonds):
    m = random_mpo(out_f, in_f, bonds)
    W = m.to_dense().detach().clone()
    m.truncate()
    torch.testing.assert_close(m.to_dense(), W, **TIGHT)
    assert all(is_left_orth(c) for c in m.cores[:-1])
    assert all(b <= f for b, f in zip(m.bond_dims, full_ranks(out_f, in_f)))
    assert len(m.spectra) == len(m.trunc_errs) == len(out_f) - 1
    assert all(e < 1e-10 for e in m.trunc_errs)


@pytest.mark.parametrize("kw", [*LIMITS, dict(ranks=[2, 4])])
def test_truncate_error_is_norm_of_discarded_tails(kw):
    m = random_mpo([2, 3, 4], [4, 3, 2], [6, 6])
    W = m.to_dense().detach().clone()
    m.truncate(**kw)
    assert fro(W - m.to_dense()) == pytest.approx(discarded(m), rel=1e-8)
    assert all(is_left_orth(c) for c in m.cores[:-1])


@pytest.mark.parametrize("rel_err", [0.05, 0.2, 0.5, 0.9])
def test_truncate_rel_err(rel_err):
    m = random_mpo([2, 2, 2, 2], [3, 2, 2, 2], [5, 8, 4])
    W = m.to_dense().detach().clone()
    m.truncate(rel_err=rel_err)
    check_rel_err(m, W, rel_err)


@pytest.mark.parametrize("kw", [*LIMITS, dict(ranks=[2, 5, 3])])
def test_truncate_matches_tt_svd(kw):
    # rounding an exact MPO must give the same result as TT-SVD of its dense W
    out_f, in_f = SHAPES[3]
    lin = make_linear(out_f, in_f)
    direct = MPOLinear.from_linear(lin, out_f, in_f, **kw)
    rounded = MPOLinear.from_linear(lin, out_f, in_f)
    rounded.truncate(**kw)
    assert rounded.bond_dims == direct.bond_dims
    torch.testing.assert_close(rounded.to_dense(), direct.to_dense(), **TIGHT)
    assert discarded(rounded) == pytest.approx(discarded(direct), rel=1e-8, abs=1e-12)


def test_truncate_is_idempotent():
    m = random_mpo([2, 3, 4], [4, 3, 2], [6, 6])
    m.truncate(max_bond=2)
    W, bonds = m.to_dense().detach().clone(), m.bond_dims
    m.truncate(max_bond=2)
    assert m.bond_dims == bonds
    torch.testing.assert_close(m.to_dense(), W, **TIGHT)


@pytest.mark.parametrize("op", [lambda m: m.canonicalize(1), lambda m: m.truncate(max_bond=2)], ids=["canonicalize", "truncate"])
def test_gauge_ops_replace_core_parameters(op):
    # the contract behind "re-create the optimizer after": old Parameters are gone, new ones train
    m = random_mpo([2, 3, 4], [4, 3, 2], [6, 6], dtype=torch.float32)
    old, bias = list(m.cores), m.bias
    op(m)
    assert all(c is not o for c in m.cores for o in old)
    assert m.bias is bias
    assert all(isinstance(c, nn.Parameter) and c.requires_grad and c.dtype == torch.float32 for c in m.cores)
    m(torch.randn(3, 24)).sum().backward()
    assert all(c.grad is not None for c in m.cores)


# ---------- forward ----------

@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_forward_modes_match_dense_weight(out_f, in_f, mode, bias):
    m = MPOLinear.from_linear(make_linear(out_f, in_f, bias), out_f, in_f, max_bond=3)
    m.mode = mode
    x = torch.randn(7, math.prod(in_f), dtype=torch.float64)
    torch.testing.assert_close(m(x), F.linear(x, m.to_dense(), m.bias), **TIGHT)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lead", [(), (1,), (2, 3), (2, 3, 4)])
def test_forward_keeps_leading_dims(mode, lead):
    out_f, in_f = SHAPES[1]
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=3)
    m.mode = mode
    x = torch.randn(*lead, 24, dtype=torch.float64)
    y = m(x)
    assert y.shape == (*lead, 24)
    torch.testing.assert_close(y, F.linear(x, m.to_dense(), m.bias), **TIGHT)


@pytest.mark.parametrize("mode", MODES)
def test_forward_non_contiguous_input(mode):
    out_f, in_f = SHAPES[2]
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=3)
    m.mode = mode
    x = torch.randn(30, 7, dtype=torch.float64).T
    torch.testing.assert_close(m(x), F.linear(x, m.to_dense(), m.bias), **TIGHT)


@pytest.mark.parametrize("mode", MODES)
def test_forward_float32_matches_linear(mode):
    out_f, in_f = SHAPES[3]
    lin = make_linear(out_f, in_f, dtype=torch.float32)
    m = MPOLinear.from_linear(lin, out_f, in_f)
    m.mode = mode
    x = torch.randn(7, 24)
    y = m(x)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, lin(x), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", MODES)
def test_forward_single_core(mode):
    lin = make_linear(*SINGLE)
    m = MPOLinear.from_linear(lin, *SINGLE)
    m.mode = mode
    x = torch.randn(4, 5, dtype=torch.float64)
    torch.testing.assert_close(m(x), lin(x), **TIGHT)


def test_unknown_mode_raises():
    m = random_mpo([2, 3], [4, 5], [6])
    m.mode = "fast"
    with pytest.raises(ValueError, match="fast"):
        m(torch.randn(2, 20, dtype=torch.float64))


@pytest.mark.parametrize("mode", MODES)
def test_forward_rejects_wrong_input_dim(mode):
    m = random_mpo([2, 3], [4, 5], [6], bias=False)  # without bias nothing else would catch it
    m.mode = mode
    with pytest.raises(AssertionError, match="expected 20 features, got 40"):
        m(torch.randn(3, 40, dtype=torch.float64))  # 40 = 2 * in_features


@pytest.mark.parametrize("mode", MODES)
def test_forward_empty_batch(mode):
    m = random_mpo([2, 3], [4, 5], [6])
    m.mode = mode
    assert m(torch.empty(0, 20, dtype=torch.float64)).shape == (0, 6)  # nn.Linear allows it


# ---------- backward ----------

@pytest.mark.parametrize("mode", MODES[1:])
@pytest.mark.parametrize("out_f, in_f", SHAPES)
def test_backward_matches_dense(out_f, in_f, mode):
    m = MPOLinear.from_linear(make_linear(out_f, in_f), out_f, in_f, max_bond=3)
    x = torch.randn(5, math.prod(in_f), dtype=torch.float64, requires_grad=True)
    target = torch.randn(5, math.prod(out_f), dtype=torch.float64)

    def grads(mode):
        m.mode, x.grad = mode, None
        m.zero_grad()
        F.mse_loss(m(x), target).backward()
        return [p.grad.clone() for p in m.parameters()] + [x.grad.clone()]

    for g, ref in zip(grads(mode), grads("dense")):
        torch.testing.assert_close(g, ref, **TIGHT)


@pytest.mark.parametrize("mode", MODES)
def test_gradcheck(mode):  # functional_call also guards split against slicing the ParameterList
    m = random_mpo([2, 1, 2], [1, 2, 3], [2, 3])
    m.mode = mode
    names = [n for n, _ in m.named_parameters()]
    params = [p.detach().clone().requires_grad_() for p in m.parameters()]
    x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, *ps: functional_call(m, dict(zip(names, ps)), (x,)), (x, *params))


# ---------- device ----------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_end_to_end():
    out_f, in_f = SHAPES[1]
    m = MPOLinear.from_linear(make_linear(out_f, in_f, dtype=torch.float32).cuda(), out_f, in_f)
    m.truncate(max_bond=3)
    m.canonicalize(1)
    assert all(c.is_cuda for c in m.cores) and m.bias.is_cuda
    x = torch.randn(5, 24, device="cuda")
    ref = F.linear(x, m.to_dense(), m.bias)
    for mode in MODES:
        m.mode = mode
        torch.testing.assert_close(m(x), ref, rtol=1e-4, atol=1e-5)
