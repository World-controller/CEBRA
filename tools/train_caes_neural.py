"""Convenience training entry; the implementation lives in cebra_training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cebra import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
