# Pure-vector neural CAES checkpoints

The public dataset configs load **only** these two neural checkpoints:

| File | Training | Best epoch | Inference |
|---|---|---:|---|
| `caes-2wiki-pure.pt` | 14,576 2WikiMultiHopQA questions, default round-entry MSE | 12 | HotpotQA |
| `caes-hotpotqa-pure.pt` | 4,811 HotpotQA questions, sequential Oracle + orth 0.02 | 1 | 2WikiMultiHopQA / MuSiQue |

Each contains four coverage-MLP tensors (`5378 → 384 → 384`), the fixed BGE-base/384/uniform contract, safe primitive training metadata and internal-validation provenance. They do **not** contain BGE encoder weights, a corpus, optimizer state, raw trajectories or private filesystem paths. The frozen, unused question-weight mapping was removed; all active coverage tensors are copied elementwise from the locked original model. Sidecars record source and converted SHA-256 values. No release-time benchmark training is performed.

`tools/import_neural_checkpoint.py` performs this explicit conversion with contract checks. `torch.load(..., weights_only=True)` is used by the public loader; nine-feature pickle scorers are not accepted. Only load model artifacts from sources you trust.

Old `.pkl` files may remain in a developer checkout as byte-preserved historical provenance. They have no public config binding, are not read by the neural CLI and are excluded from anonymous exports. They are not the paper's current CAES implementation.
