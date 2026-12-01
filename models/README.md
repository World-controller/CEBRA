# Paper CAES checkpoints

The dataset configs bind the following two converted neural checkpoints:

| File | Training source | Internal train / val | Best epoch | Inference |
|---|---|---:|---:|---|
| `caes-2wiki-trajectory.pt` | 14,576 2WikiMultiHopQA questions; round-entry MSE | 13,118 / 1,458 | 11 | HotpotQA, MuSiQue |
| `caes-hotpotqa-trajectory.pt` | 4,811 HotpotQA questions; round-entry MSE + orthogonality 0.002 | 4,329 / 482 | 7 | 2WikiMultiHopQA |

Each contains the active `5382 → 384 → 384` coverage MLP and the fixed BGE-base/trajectory-feature contract. The unused question-weight mapping is not part of inference because the paper uses uniform weights. The source checkpoints store the first three embedding blocks in query/sub-query/chunk order; the public tensors permute those columns so inference follows the paper's query/chunk/sub-query order without changing the represented function. The files contain no encoder weights, optimizer state, raw trajectories, benchmark split IDs or filesystem paths. The `.meta.json` sidecars record source/checkpoint SHA-256 values, safe training metadata and the converted-model hash.

`tools/import_neural_checkpoint.py` performs the contract-checked conversion from the named frozen research checkpoints. It verifies the first-layer permutation on synthetic vectors; no training, calibration or model selection occurs during conversion. The public loader uses `torch.load(..., weights_only=True)` and rejects the former 5378-input pure-vector checkpoints.
