# Reproducibility: pure-vector neural CAES

## Encoding contract

- Encoder: `BAAI/bge-base-en-v1.5`, pinned revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`.
- CLS pooling, FP32 L2 normalization, maximum length 512, evaluation mode, `requires_grad=False` throughout.
- Query and every round subquery: prepend **exactly** `Represent this sentence for searching relevant passages: ` (including the trailing space).
- Chunk: `title + "\n" + text`; with an empty title use text alone, **without** the query prefix.
- Chunks are stored as an FP16 `vectors.npy` and opaque-ID `ids.json` bijection; lookup promotes to FP32 without a second normalization step.
- Query/subquery vectors are stored as FP32. Missing IDs or cache texts fail explicitly; scoring never silently rebuilds a vector library.
- Metadata validates encoder identity, revision, dimension and prefix. Existing BGE-base v2 stores and Phase P v2 query caches are accepted read-only. Small-model or mismatched-prefix caches are rejected.

Explicit preparation, if no compatible cache exists:

```bash
python src/cebra.py encode-chunks --fpath data/corpus.jsonl \
  --output data/vectors --dataset custom --encoder-device cuda
python src/cebra.py encode-queries --fpath data/train.jsonl \
  --output data/train-query-cache --encoder-device cuda
python src/cebra.py encode-queries --fpath data/calibration.jsonl \
  --output data/calibration-query-cache --encoder-device cuda
```

These commands may download the pinned encoder from its official model host. Use `--local-files-only` to disallow downloads and configure the standard `HF_HOME`/`HF_HUB_CACHE` for an already cached pinned snapshot. Arbitrary local model-path overrides are deliberately not accepted: matching hidden size alone does not identify BGE-base. Encoding is unsupervised, but each command only reads the input explicitly named. No command searches for evaluation files. A caller can pass a query cache or use the frozen encoder online; chunk lookup is always offline.

## Training contract

`train` reads only the supplied training file. The question IDs are sorted, shuffled with `random.Random(42)`, and the first `ceil(0.1*N)` are internal validation; all occurrences of a question stay together. Thus 14,576 questions split into 13,118/1,458 and 4,811 into 4,329/482. Duplicate/missing question IDs are errors.

For oracle evidence `G`, `Gamma(c) = split(c.id, "//") ∩ G` and `Cov(S)` is the fraction of covered gold IDs. The continuous target is `Cov(S ∪ {c}) - Cov(S)`; it is not a binary target. Compound IDs remain **opaque** in the vector index.

Default training uses unweighted MSE over all valid candidate occurrences in each batch, including upstream TERMINATE candidates. All targets and predicted states in a round use its Oracle entry snapshot. At round end, candidates are visited in the fixed original order and only true positive marginal contributors enter the Oracle state. No labels, info, ranks, fitted scalers or lexical features enter the MLP.

The optional `--oracle-update sequential --orth-lambda 0.02` recipe recomputes each candidate target after previous Oracle positives, immediately taking the max with a positive's current representation. The state is **not detached**. The extra loss is `lambda * mean(cos(p_a,p_b))` over within-question sequential-positive occurrence pairs whose nonempty gold sets are disjoint. Same-fact aliases and overlapping gold sets are not repelled. A batch with no pairs contributes differentiable zero.

Validation always uses the **round-entry** MSE, even for sequential training; the minimum `val_mse` uniquely selects `best.pt` (earlier epoch wins exact ties). This matches the locked cross-dataset model, not the later experimental round-orth/val-total variants. Defaults run all 20 epochs (`--patience 0`); optional patience also watches only `val_mse`. Logs contain train/val MSE, positive-gain MAE, mean question-level gold-pair cosine, disjoint-pair validation cosine, and uniform-weight entropy. No gold-pair case is represented by JSON null for the gold-cosine diagnostic, not NaN.

`summary.json` includes best epoch and `checkpoint_reload_max_abs_error`, checked against every saved validation prediction. The checkpoint contains the fixed architecture/encoding contract, not an externally supplied weight-temperature or feature-mode switch.

## Calibrate on a disjoint split

Create a manifest with `dataset`, `split: "calibration"`, `samples`, SHA-256 of the exact calibration JSONL bytes, and the ordered `question_ids` list. The supplied synthetic manifest illustrates the schema. Both training and internal-validation IDs are checked for overlap.

```bash
python src/cebra.py calibrate --model outputs/default-training/best.pt \
  --vectors data/vectors --query-cache data/calibration-query-cache \
  --fpath data/calibration.jsonl --split-manifest data/calibration.manifest.json \
  --output outputs/calibration-lock.json
```

The only search space is the fixed 103-threshold set in Section 4.4. Budget-only B=3 supplies `K_ref/R_ref/E_ref` on exactly the same questions. Selection uses `F_strict → F_recall → H` and `(|K-K_ref|, -Recall, Empty, threshold)`. Since every point uses the same N questions, budget-distance ties are computed from integer total unique-chunk counts, avoiding binary-float asymmetry in otherwise equal distances. Recall equality uses a fixed absolute `1e-12` numerical guard for fractional macro-mean rounding; `delta` remains exactly `.01`, not a tunable value. There is no search over minimum retention or a base/safe branch. Zero-valued `min_keep_per_iter` in output is compatibility metadata only; nonzero historical locks are rejected.

Every threshold replays the full sequential **round** process: changing a threshold can change later states and scores. Only the state-independent occurrence representations are cached across thresholds; decisions or residual scores are never reused across operating points.

## Locked inference and metrics

Prepare a compatible query cache for the explicitly chosen evaluation split (or use the frozen online encoder). Then:

```bash
python src/cebra.py retain --model outputs/default-training/best.pt \
  --lock outputs/calibration-lock.json --vectors data/vectors \
  --query-cache data/evaluation-query-cache --fpath data/evaluation.jsonl \
  --output outputs/retained.jsonl
python src/cebra.py evaluate --fpath outputs/retained.jsonl \
  --output outputs/retrieval-metrics.json
```

Alternatively use `--config configs/hotpotqa.json` (or `2wiki.json`, `musique.json`) instead of `--model/--lock` for the bundled, Cal-locked neural checkpoints. These configurations are dataset-specific; do not assume transfer to different trajectories or splits.

Recall averages per-question gold evidence coverage, including empty contexts. Full-Cov counts questions with nonempty gold and complete coverage. K is the number of distinct retained chunk IDs, Words counts whitespace-separated retained passage-body words, Empty is a count, and Dup-Rate is `(raw keeps - unique keeps) / raw keeps` across the dataset. Metrics do not reweight questions by gold-set size. No Answer-in-Context or reader scores are inferred from retrieval metrics.

## Verification boundary

`python -m pytest -q` exercises synthetic inputs, encoder freezing/pooling via mocks, training objectives, mathematical properties, BAOS tiers/ties, bundled weight contracts, and the complete CLI. It does not download BGE or reproduce full GPU/reader results. Checkpoint conversion copies coverage tensors and validates elementwise equality; it is not retraining. Existing frozen experiments, manifests and upstream reference modules are not rewritten by this migration.
