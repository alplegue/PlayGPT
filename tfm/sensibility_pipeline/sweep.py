import copy
import json
import os
import torch
from tfm.sensibility_pipeline.exp_utils import load, split_tokens, eval_loss, split_qkv, LowRankLinear
from tfm.train import batches
from tfm.mpo import MPOLinear

FACTORS = {64: [4, 4, 4], 128: [4, 4, 8], 256: [4, 8, 8]}  # width -> MPO factors (d = 3); a new width raises KeyError
DEVICE = "cuda" if torch.cuda.is_available() else "mps"


def compress(linear, method, rel_err):
    """Dense nn.Linear -> compressed module with the same interface (forward, to_dense, n_params)."""
    device = linear.weight.device
    linear = copy.deepcopy(linear).cpu()  # float64 SVD on CPU: MPS has neither float64 nor linalg.svd
    if method == "mpo":
        comp = MPOLinear.from_linear(linear, FACTORS[linear.out_features], FACTORS[linear.in_features], rel_err=rel_err)
    elif method == "svd":
        comp = LowRankLinear(linear, rel_err)
    else:
        raise ValueError(f"unknown method {method!r}")
    return comp.to(device)


def heal(model, comp, data, steps, lr, batch_size=32):
    """Train only comp's parameters on train batches; the rest of the model is frozen."""
    torch.manual_seed(0)
    opt = torch.optim.AdamW(comp.parameters(), lr=lr)
    for x, y in batches(data, steps, batch_size, model.block_size):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def run_sweep(ckpt_path, rel_err, out_path, heal_steps=0, heal_lr=3e-4, device=DEVICE):
    """One run = one matrix compressed, the rest dense. Order: every Q, then every K, then every V."""
    model, ck = load(ckpt_path, device)
    split_qkv(model)
    model.requires_grad_(False)  # healing trains only the compressed matrix
    train, val = (t.to(device) for t in split_tokens(ck))
    base = eval_loss(model, val)
    print(f"dense val loss {base:.4f} over {len(val)} tokens")

    done = set()
    if os.path.exists(out_path):  # resume after a Colab disconnect: skip runs already written
        done = {(r["proj"], r["layer"], r["method"]) for r in map(json.loads, open(out_path))}

    with open(out_path, "a") as f:
        for proj in ["q_proj", "k_proj", "v_proj"]:
            for layer in range(len(model.blocks)):
                att = model.blocks[layer].att
                dense = getattr(att, proj)
                W = dense.weight.detach()
                for method in ["mpo", "svd"]:
                    if (proj, layer, method) in done:
                        continue
                    comp = compress(dense, method, rel_err)
                    setattr(att, proj, comp)      # swap in the compressed matrix
                    loss = eval_loss(model, val)
                    dW = comp.to_dense().detach() - W
                    achieved = (torch.linalg.norm(dW) / torch.linalg.norm(W)).item()
                    assert achieved <= rel_err + 1e-5, f"{proj} {layer} {method}: {achieved:.4f} > {rel_err}"
                    rec = dict(proj=proj, layer=layer, method=method, rel_err=rel_err, achieved=achieved,
                               params=comp.n_params, dense_params=W.numel(),
                               structure=comp.bond_dims if method == "mpo" else comp.rank,
                               base_loss=base, loss=loss, delta=loss - base)
                    if heal_steps:
                        heal(model, comp, train, heal_steps, heal_lr)
                        healed = eval_loss(model, val)
                        dist = (torch.linalg.norm(comp.to_dense().detach() - W) / torch.linalg.norm(W)).item()
                        rec |= dict(heal_steps=heal_steps, heal_lr=heal_lr, loss_healed=healed, delta_healed=healed - base,
                                    achieved_healed=dist)
                    setattr(att, proj, dense)     # restore: the next run starts from the dense model
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"{proj} L{layer} {method}: params {rec['params']}/{rec['dense_params']} "
                          f"err {achieved:.3f} loss {loss:.4f} ({loss - base:+.4f}) {rec['structure']}"
                          + (f" healed {rec['loss_healed']:.4f} ({rec['delta_healed']:+.4f})" if heal_steps else ""))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt_path", type=str)
    parser.add_argument("rel_err", type=float)
    parser.add_argument("out_path", type=str)
    parser.add_argument("--heal_steps", type=int, default=0)
    parser.add_argument("--heal_lr", type=float, default=3e-4)
    args = parser.parse_args()
    run_sweep(args.ckpt_path, args.rel_err, args.out_path, args.heal_steps, args.heal_lr)