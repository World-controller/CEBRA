from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Small CPU tests should not spawn a full workstation-sized BLAS thread pool.
import torch
torch.set_num_threads(2)
