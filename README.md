# PlayGPT

**Compressing a small decoder-only transformer with tensor networks.**

This is the working repository for my MSc thesis at UPM on model tensorization. It holds a character/BPE-level GPT trained on *Don Quijote*, used as a testbed. It also holds `MPOLinear`, a drop-in replacement for `nn.Linear` that stores the weight matrix as a Matrix Product Operator (MPO, also called a tensor train). The compression and its sensitivity analysis are built on these two pieces. This thesis is being conducted under the supervision of Prof. José Ramón Pareja Monturiol [TensorKrowch](https://github.com/joserapa98/tensorkrowch).

> Status: work in progress. The baseline models and the MPO layer are done and tested. The per-layer sensitivity study is under way.

---

## Contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Usage](#usage)
- [Baseline results](#baseline-results)
- [Tests](#tests)
- [Background](#background)

## Overview

| Component | Description |
|---|---|
| `tfm.model` | Reference decoder-only transformer: multi-head causal self-attention, MLP, pre-norm residual blocks. |
| `tfm.model_optimized` | Same architecture with a fused QKV projection and `scaled_dot_product_attention`, built for `torch.compile` and bf16 autocast. |
| `tfm.train` | Benchmarks 2 models × 2 tokenizers (char, BPE-512) × `torch.compile` on/off × AMP on/off. Logs loss, throughput, FLOPs per token and MFU for each run. |
| `tfm.generate` | Streams samples from a checkpoint, with temperature and top-k sampling. |
| `tfm.sensitivity` | Per-matrix sensitivity sweep: compresses one Q/K/V projection at a time (MPO vs truncated SVD) at a given `rel_err`, measures the validation loss, and optionally heals the compressed matrix with the rest of the model frozen. |
| `tfm.mpo` | `MPOLinear`: TT-SVD decomposition of a dense layer with bond truncation by `max_bond`, `rel_err` or explicit `ranks`. Also includes canonicalization and re-truncation, and four interchangeable forward contractions (`dense`, `sweep`, `split`, `einsum`). |

## Repository layout

```
tfm/            Thesis code (installable package)
  sensitivity/  Compression sensitivity sweep and healing
experiments/    peak_flops.py and local analysis notebooks (not published)
tests/          pytest suite for tfm.mpo
data/           Training corpus (quijote.txt)
checkpoints/    Trained models (*.pt)
logs/           Git-ignored run logs
  train/        One JSON per training run
  sweeps/       One JSONL per sensitivity sweep
figures/        Published results
  training/     Training benchmark and loss curves
  sensitivity/  Compression and healing results
learning/       Coursework: Karpathy's Zero to Hero (micrograd, makemore) and TensorKrowch tutorials
```

## Setup

Requires Python ≥ 3.10.

```bash
git clone https://github.com/alplegue/PlayGPT.git
cd PlayGPT
pip install torch tokenizers pytest          # core
pip install tensorkrowch pandas matplotlib    # notebooks
pip install -e .                              # makes `tfm` importable from anywhere
```

All file paths come from `tfm.ROOT`, so scripts and notebooks work from any working directory.

## Usage

**Train.** Without arguments it runs the benchmark grid; with `--d_model` it trains a single model. It writes `logs/train/*.json` and `checkpoints/*.pt`, and uses CUDA if available, otherwise MPS.
```bash
python -m tfm.train
python -m tfm.train --d_model 256 --n_layers 6 --n_heads 8 --steps 1700 --tag d256L6_s1700
```

**Generate text.**
```bash
python -m tfm.generate --prompt "En un lugar de la Mancha" --tokens 200 --temperature 0.8 --top_k 20
```

**Run a sensitivity sweep.**
```bash
python -m tfm.sensitivity.sweep checkpoints/cervantes_DecoderOnlyTransformerOpt_bpe-512.pt 0.3 logs/sweeps/sweep_bpe512_rel0.3.jsonl --heal_steps 500
```

**Compress a layer.**
```python
import torch.nn as nn
from tfm.mpo import MPOLinear

linear = nn.Linear(512, 128)
mpo = MPOLinear.from_linear(linear, out_factors=[4, 4, 8], in_factors=[8, 8, 8], max_bond=16)
mpo.mode = "sweep"           # contract core by core instead of rebuilding W
print(mpo, mpo.compression)  # bond dims and compression ratio
print(mpo.trunc_errs)        # discarded singular-value norm per bond
```

## Baseline results

Both models use 4 layers, 4 heads, `d_model = 128`, context 64, 10k steps, batch 32 and AdamW at lr 1e-3. They were trained on an Apple M4 (MPS) with `torch.compile` and bf16 AMP. Validation loss is cross-entropy per character, which makes the char and BPE tokenizers comparable.

| Model | Tokenizer | Params | Val loss / char | Throughput (tok/s) | MFU | Train time |
|---|---|---|---|---|---|---|
| Reference | char | 813k | 1.280 | 71k | 16% | 287 s |
| Optimized | char | 812k | 1.279 | 221k | 45% | 93 s |
| Reference | BPE-512 | 925k | 1.302 | 65k | 16% | 314 s |
| Optimized | BPE-512 | 924k | 1.303 | 138k | 32% | 148 s |

MFU is measured against the peak throughput from `experiments/peak_flops.py`. The optimized model trains about 3× faster on characters with the same final loss. Plots of all 16 runs are in [`figures/training/`](figures/training/).

<p align="center">
  <img src="figures/training/efficiency.png" width="48%">
  <img src="figures/training/loss_vs_time_compute.png" width="48%">
</p>

## Tests

```bash
pytest
```

The tests cover `MPOLinear` construction, TT-SVD exactness and truncation error bounds, canonical gauge, rank selection, checkpoint round-trips and agreement between all forward modes and the dense weight.

## Background

The project grew out of working through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series. That coursework is kept in `learning/`. After building the decoder, the next step was learning tensor-network methods with [TensorKrowch](https://github.com/joserapa98/tensorkrowch) and applying them to compress the model.
