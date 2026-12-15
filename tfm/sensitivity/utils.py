import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tfm.model_optimized import DecoderOnlyTransformerOpt
from tfm.train import load_text, PATH


def load(path, device):
    """Checkpoint saved by the training script -> model in eval mode + the raw checkpoint dict."""
    ck = torch.load(path, map_location=device)
    model = DecoderOnlyTransformerOpt(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def split_tokens(ck, text_path=PATH):
    """(train, val) with the same 90/10 split as training, encoded with the checkpoint's own tokenizer."""
    text = load_text(text_path)
    n = int(0.9 * len(text))
    if "tokenizer" in ck:
        tok = Tokenizer.from_str(ck["tokenizer"])
        encode = lambda s: tok.encode(s).ids
    else:
        stoi = {c: i for i, c in enumerate(ck["chars"])}
        encode = lambda s: [stoi[c] for c in s]
    return torch.tensor(encode(text[:n])), torch.tensor(encode(text[n:]))


@torch.no_grad()
def eval_loss(model, data, batch_size=256):
    """Mean token loss over every non-overlapping window of the set: deterministic, no sampling noise."""
    T = model.block_size
    n = (len(data) - 1) // T
    x, y = data[: n * T].view(n, T), data[1 : n * T + 1].view(n, T)
    total = 0.0
    for s in range(0, n, batch_size):
        _, loss = model(x[s : s + batch_size], y[s : s + batch_size])
        total += loss.item() * len(x[s : s + batch_size])
    return total / n


class LowRankLinear(nn.Module):
    """SVD baseline: W ~ A @ B, rank = smallest r with ||S[r:]|| <= rel_err * ||W|| (Eckart-Young: optimal)."""

    def __init__(self, linear, rel_err):
        super().__init__()
        W = linear.weight.detach()
        U, S, Vh = torch.linalg.svd(W.double(), full_matrices=False)
        tail = S.flip(0).pow(2).cumsum(0).flip(0).sqrt()
        r = max(1, int((tail > rel_err * torch.linalg.norm(S)).sum()))
        self.A = nn.Parameter((U[:, :r] * S[:r]).to(W.dtype))  # (out, r)
        self.B = nn.Parameter(Vh[:r].to(W.dtype))  # (r, in)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def forward(self, x):
        y = (x @ self.B.T) @ self.A.T
        return y if self.bias is None else y + self.bias

    def to_dense(self):
        return self.A @ self.B

    @property
    def rank(self):
        return self.A.shape[1]

    @property
    def n_params(self):
        return self.A.numel() + self.B.numel()


class SplitQKV(nn.Module):
    """Your MultiHead with W_qkv split into q_proj / k_proj / v_proj (Llama/Qwen layout). Same outputs."""

    def __init__(self, att):
        super().__init__()
        self.h, self.d_k, self.d_v, self.W_o = att.h, att.d_k, att.d_v, att.W_o
        sizes = [self.h * self.d_k, self.h * self.d_k, self.h * self.d_v]
        W, b = att.W_qkv.weight.detach(), att.W_qkv.bias
        projs = []
        for Wp, bp in zip(W.split(sizes), b.detach().split(sizes) if b is not None else [None] * 3):
            lin = nn.Linear(W.shape[1], Wp.shape[0], bias=bp is not None).to(W.device)
            lin.weight.data.copy_(Wp)
            if bp is not None:
                lin.bias.data.copy_(bp)
            projs.append(lin)
        self.q_proj, self.k_proj, self.v_proj = projs

    def forward(self, X):
        B, T, _ = X.shape
        q = self.q_proj(X).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.k_proj(X).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.v_proj(X).view(B, T, self.h, self.d_v).transpose(1, 2)
        out = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.W_o(out.transpose(1, 2).reshape(B, T, self.h * self.d_v))


def split_qkv(model):
    for blk in model.blocks:
        blk.att = SplitQKV(blk.att)
    return model