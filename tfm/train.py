import os
import json
import time
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from tfm.model import DecoderOnlyTransformer
from tfm.model_optimized import DecoderOnlyTransformerOpt


'''''I would like to remark some optimizations that have been made in the model_optimized.py file:
    - moving the model to the apple silicon GPU
    - compiling the model with torch.compile, which is a new feature in PyTorch 2.0
    - compiling the training and evaluation graphs outside the timer to avoid including compilation time in the training time measurement
    - using torch.autocast to automatically cast tensors to the appropriate data type for faster computation
    - using torch.no_grad to disable gradient calculation during evaluation, which can save memory and computation
    - vectorization of the funcion get_batches and instantiation of the data tensor in the GPU
    - fused calculations in the AdamW optimizer, reduction of kernel launches
    '''

from tfm import ROOT

PATH = ROOT / "data/quijote.txt"
LOG_DIR = ROOT / "logs/train"
CKPT_DIR = ROOT / "checkpoints"
PERMITTED = set("abcdefghijklmnñopqrstuvwxyzáéíóúü"
               "ABCDEFGHIJKLMNÑOPQRSTUVWXYZÁÉÍÓÚÜ"
               " \n.,;:¡!¿?-'\"()")

def load_text(path):
    with open(path, encoding="utf-8") as f:
        return "".join(c for c in f.read() if c in PERMITTED)


def BPETokenizer_train(text, vocab_size):

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([text], trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    
    return tok


def tokenize(train_text, val_text, bpe_vocab=None):

    if bpe_vocab is None:
        chars = sorted(set(train_text + val_text))
        stoi = {c: i for i, c in enumerate(chars)}
        enc, vocab_size, tok_state = (lambda s: [stoi[c] for c in s]), len(chars), {"chars": chars}
    else:
        tok = BPETokenizer_train(train_text, bpe_vocab)
        enc, vocab_size, tok_state = (lambda s: tok.encode(s).ids), tok.get_vocab_size(), {"tokenizer": tok.to_str()}

    return torch.tensor(enc(train_text)), torch.tensor(enc(val_text)), vocab_size, tok_state


def batches(data, n_batches, batch_size, block_size):

    offsets = torch.arange(block_size + 1, device=data.device) #(T + 1,) tensor
    for _ in range(n_batches):
        ix = torch.randint(len(data) - block_size, (batch_size,), device=data.device).unsqueeze(1)  # (B, 1)
        chunk = data[ix + offsets]  # (B, block_size+1), single gather

        yield chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, data, batch_size, amp, iters=20):

    model.eval()
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
        losses = [model(x, y)[1] for x, y in batches(data, iters, batch_size, model.block_size)]
    model.train()

    return torch.stack(losses).mean().item()

def flops_per_token(model, n_layers, d_model):
    # 6N (fwd+bwd of weights) + 12·L·T·d (attention matmuls, no params)
    N = sum(p.numel() for p in model.parameters())
    return 6 * N + 12 * n_layers * model.block_size * d_model


def train(model, train_data, val_data, steps, batch_size, amp, fpt, lr=1e-3, eval_every=100):

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
    history = []
    training_throughput = 0.0

    for step, (x, y) in enumerate(batches(train_data, steps, batch_size, model.block_size)):
        if step % eval_every == 0:
            if step > 0:
                sync()
                training_throughput = batch_size * model.block_size * eval_every / (time.time() - t0)
            train_loss = evaluate(model, train_data, batch_size, amp)
            val_loss = evaluate(model, val_data, batch_size, amp)
            history.append((step, train_loss, val_loss, training_throughput))
            print(f"step {step}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, tokens/s {training_throughput:.2f}, TFLOP/s {training_throughput * fpt / 1e12:.2f}")
            t0 = time.time()

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return history


def sync():
    torch.cuda.synchronize() if device == "cuda" else torch.mps.synchronize()


SEED = 0
PEAK_TFLOPS = {"mps": {True: 2.83, False: 2.54}}  # amp (bf16) / fp32, measured with peak_flops.py on M4; none for cuda yet

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="No args: full benchmark grid. With --d_model: one Opt / BPE-512 / compiled run.")
    parser.add_argument("--d_model", type=int)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tag", default="", help="suffix for the checkpoint/log name, so the default checkpoints are not overwritten")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps"
    text = load_text(PATH)
    n = int(0.9 * len(text))
    train_text, val_text = text[:n], text[n:]
    train_cfg = dict(steps=args.steps, batch_size=32, lr=1e-3, eval_every=100)
    model_cfg = dict(block_size=64, d_model=128, n_heads=4, n_layers=4)
    transformers = [DecoderOnlyTransformerOpt, DecoderOnlyTransformer]
    tokenizers = [("char", None), ("bpe-512", 512)]
    precisions = [(True, True), (True, False), (False, True), (False, False)]  # (compile, amp)
    if args.d_model:
        model_cfg |= dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers)
        transformers, tokenizers, precisions = [DecoderOnlyTransformerOpt], [("bpe-512", 512)], [(True, args.amp)]
    suffix = f"_{args.tag}" if args.tag else ""

    for transformer in transformers:

        for name, bpe_vocab in tokenizers:

            train_data, val_data, vocab_size, tok_state = tokenize(train_text, val_text, bpe_vocab)
            train_data = train_data.to(device)
            val_data = val_data.to(device)

            config = dict(vocab_size=vocab_size, **model_cfg)

            for use_compile, amp in precisions:

                torch.manual_seed(SEED)
                cfg = train_cfg | dict(amp=amp)
                raw_model = transformer(**config).to(device)
                model = torch.compile(raw_model) if use_compile else raw_model

                # warm-up: compile train and eval graphs outside the timer
                x, y = next(batches(train_data, 1, cfg["batch_size"], model.block_size))
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):  # same precision as training
                    model(x, y)[1].backward()
                model.zero_grad(set_to_none=True)
                evaluate(model, val_data, cfg["batch_size"], amp, iters=1)

                fpt = flops_per_token(raw_model, config["n_layers"], config["d_model"])
                sync()
                t0 = time.time()
                history = train(model, train_data, val_data, fpt=fpt, **cfg)
                sync()
                elapsed = time.time() - t0
                training_throughput_avg = (cfg["steps"] * cfg["batch_size"] * model.block_size) / elapsed
                tflops_avg_incl_eval = training_throughput_avg * fpt / 1e12
                r_train = len(train_data) / len(train_text)
                r_val = len(val_data) / len(val_text)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                run = f"{transformer.__name__}_{name}_compile{int(use_compile)}_amp{int(amp)}{suffix}"
                peak = PEAK_TFLOPS.get(device, {}).get(amp)
                log = {
                    "name": run,
                    "date": stamp,
                    "seed": SEED,
                    "device": device,
                    "compile": use_compile,
                    "model": config,
                    "n_params": sum(p.numel() for p in model.parameters()),
                    "train": cfg,
                    "tokens": dict(train=len(train_data), val=len(val_data), chars_per_token=1 / r_train),
                    "train_time_s": elapsed,
                    "training_throughput_avg": training_throughput_avg,
                    "flops_per_token": fpt,
                    "tflops_avg_incl_eval": tflops_avg_incl_eval,
                    "peak_tflops": peak,
                    "history": [dict(step=s, train=t, val=v, train_per_char=t * r_train, val_per_char=v * r_val, training_throughput=ttp,
                                     tflops=ttp * fpt / 1e12, mfu=ttp * fpt / 1e12 / peak if peak else None)
                                for s, t, v, ttp in history],
                }
                with open(LOG_DIR / f"{stamp}_{run}.json", "w") as f:
                    json.dump(log, f, indent=2)
                torch.save({"model": raw_model.state_dict(), "config": config, **tok_state}, CKPT_DIR / f"cervantes_{transformer.__name__}_{name}{suffix}.pt")
