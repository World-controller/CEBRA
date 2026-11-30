# Synthetic smoke fixtures

All names, questions and passages are fictional fixtures, not sampled benchmark data. Train, calibration and evaluation IDs are disjoint. The fixtures include empty contexts, repeated evidence and rejected candidates; the historical `test.jsonl` name denotes this synthetic fixture only.

Run `python tools/smoke_example.py --output outputs/smoke-neural` from the repository root. It creates random normalized synthetic vectors, marks them explicitly, trains the neural MLP for two epochs and exercises the full CLI without downloading BGE or calling a reader. Numeric smoke outputs are not research results.
