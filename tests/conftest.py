import sys
from pathlib import Path

import pytest
import torch

# MPO/ holds MPO.py: put it first so `import MPO` finds the module, not the folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
