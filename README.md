# PlayGPT
This is a small repo where I am reviewing/learning DL fundamentals for my master thesis. The course that I am following is Zero to Hero series from Andrej Karpathy and following his guidance on the exercises he proposes and playing out with the PyTorch library to get familiarised with it. After finishing the series and building out the first decoder, I tensorized it with TensorKrowch library under supervision of its autor, how cool ;).

## Layout
```
tfm/           thesis code (installable package)
  model.py, model_optimized.py   decoder-only transformer (char / BPE)
  train.py, generate.py          training and sampling
  mpo.py                         MPOLinear: TT-SVD of nn.Linear into an MPO
experiments/   scripts and notebooks that use tfm (sensitivity pipeline, peak FLOPS, analysis)
tests/         pytest suite for tfm.mpo
data/          quijote.txt
checkpoints/   trained models (*.pt)
logs/          training run logs (json, git-ignored)
figures/       plots from experiments/notebooks/analysis.ipynb
learning/      course work: zero_to_hero (micrograd, makemore), tensorkrowch tutorials
```

## Usage
Run everything from the repo root; paths resolve from `tfm.ROOT`, so the working directory does not matter for files.
```
pip install -e .                       # needed for notebooks to `import tfm`
python -m tfm.train
python -m tfm.generate --prompt "En un lugar" --tokens 200
pytest
```
