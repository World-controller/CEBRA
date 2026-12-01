# Reproducibility: paper CAES and BAOS

## Encoding and input contract

- Encoder: `BAAI/bge-base-en-v1.5`, pinned to `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` in this artifact.
- CLS pooling, FP32 L2 normalization, max length 512, evaluation mode and frozen encoder parameters.
- Original query and each round sub-query receive exactly `Represent this sentence for searching relevant passages: ` (trailing space included).
- Chunk text is `title + "\n" + text`; if title is empty, only text is encoded. Chunk vectors are stored FP16 and promoted to FP32 for inference; query/sub-query vectors use FP32.
- Each candidate needs a matching opaque chunk ID in the vector store. IDs are not split for vector lookup or duplicate detection; only support-coverage metrics interpret `//`-joined gold IDs.

Preparation is explicit; existing paths are never rewritten:

```bash
python src/cebra.py encode-chunks --fpath data/corpus.jsonl \
  --output data/vectors --dataset hotpotqa --encoder-device cuda
python src/cebra.py encode-queries --fpath data/train.jsonl \
  --output data/train-query-cache --encoder-device cuda
python src/cebra.py encode-queries --fpath data/calibration.jsonl \
  --output data/calibration-query-cache --encoder-device cuda
```

Use `--local-files-only` to prohibit downloads. The reader does not silently encode a missing chunk or substitute a differently pinned cache.

## CAES feature and state contract

The 7-vector/2-scalar geometric block is `[q, c, u, sqrt(d)(q⊙c), |q-c|, sqrt(d)(u⊙c), |u-c|, cos(q,c), cos(u,c)]`, where `d=768`. Four values are appended in this exact order:

1. `min(round_index, 4) / 4`, with round index starting at zero.
2. `1 / (1 + eligible_rank)`, where non-`TERMINATE` candidates in each round receive zero-based ranks in trajectory order.
3. `1 / (1 + first_unique_position)`, where the first eligible occurrence of a chunk ID gets a zero-based trajectory-wide position and later occurrences reuse it.
4. `log(1 + whitespace_words(title + " " + text)) / 6`.

There is no fitted scalar standardizer. A `TERMINATE` candidate gets four zeros and cannot be retained. Other upstream labels, labeler scores, `info`, supplied rank fields and oracle annotations are not model inputs. Oracle support IDs create continuous marginal-coverage training targets only.

The coverage MLP is `Linear(5382,384) → ReLU → Linear(384,384) → Sigmoid`. Its output `p` is an occurrence representation; the scoring weight is uniformly `1/384`. For retained state `S`, `m(S)` is element-wise max pooling and the marginal score is `mean(ReLU(p-m(S)))`. All candidates in a retrieval round use the same round-entry state; retained representations update the state at round end. An ID already retained in an earlier round is masked to exactly zero gain. The source paper's monotonicity/submodularity guarantees hold for this fixed occurrence representation and uniform nonnegative weights.

## Training contract and bundled weights

Question IDs are sorted then shuffled with `random.Random(42)`; `ceil(0.1*N)` questions form internal validation. Every trajectory occurrence for a question stays in one split:

| Checkpoint | Source questions | Train / validation | Training loss | Best epoch |
|---|---:|---:|---|---:|
| `caes-2wiki-trajectory.pt` | 14,576 2WikiMultiHopQA | 13,118 / 1,458 | Round-entry unweighted MSE | 11 |
| `caes-hotpotqa-trajectory.pt` | 4,811 HotpotQA | 4,329 / 482 | Round-entry unweighted MSE + `0.002 × orthogonality` | 7 |

Both use AdamW, batch size 32 questions, 20 epochs, seed 42 and weight decay `1e-4`; learning rates are recorded in each checkpoint metadata sidecar. Best epoch is chosen by unweighted internal round-entry `val_mse`. The orthogonality term uses positive candidate representations covering disjoint nonempty gold sets from the same question; aliases or overlapping support sets are not repelled. The text encoder is frozen. The packaged files retain the active coverage MLP tensors from the referenced frozen checkpoints, with the first-layer chunk/sub-query columns permuted to the paper's declared input order; unused uniform-weight mappings and raw question-ID lists are omitted.

The HotpotQA and MuSiQue configs share the 2Wiki-trained checkpoint. The 2Wiki evaluation config uses the HotpotQA-trained checkpoint. No test questions are used for checkpoint selection or threshold calibration.

With matching source trajectories, chunk stores and query caches, the two training recipes are:

```bash
python src/cebra.py train --fpath data/2wiki-train-trajectories.jsonl \
  --vectors data/2wiki-vectors --query-cache data/2wiki-train-query-cache \
  --output outputs/caes-2wiki --device cuda --oracle-update round --orth-lambda 0
python src/cebra.py train --fpath data/hotpotqa-train-trajectories.jsonl \
  --vectors data/hotpotqa-vectors --query-cache data/hotpotqa-train-query-cache \
  --output outputs/caes-hotpotqa --device cuda --oracle-update round --orth-lambda 0.002
```

The remaining defaults are the recorded settings above.

## BAOS calibration contract

The threshold grid is `{0.0005, 0.001, 0.002, 0.005} ∪ {0.01, 0.02, ..., 0.99}`. Budget-only `B=3` defines calibration-set `K_ref`, evidence recall and empty-context reference. With `δ=0.01`, select from the first nonempty set:

1. `F_strict`: recall at least `R_ref - 0.01` and empty-context count no greater than the reference.
2. `F_recall`: recall at least `R_ref - 0.01`.
3. The full 103-point grid.

Within the selected set, minimize `|K-K_ref|`; ties prefer higher recall, fewer empty contexts, then a lower threshold. There is no minimum-per-round fallback or top-up. `B=3` is a calibration reference, not a per-question cap.

The shipped dataset configs record the paper's Cal-only `F_strict` points:

| Dataset | Questions | `τ` | Cal Recall | Cal `K` | Cal Words | Empty |
|---|---:|---:|---:|---:|---:|---:|
| HotpotQA | 1,000 | 0.10 | 85.55% | 2.722 | 216.072 | 14 |
| 2WikiMultiHopQA | 1,000 | 0.0005 | 93.10% | 2.193 | 268.795 | 11 |
| MuSiQue | 1,000 | 0.01 | 62.45% | 2.179 | 202.705 | 117 |

Use the existing config to apply a paper-locked point. To calibrate a new split, supply its own matching manifest and a disjoint query cache:

```bash
python src/cebra.py calibrate --model models/caes-2wiki-trajectory.pt \
  --vectors data/vectors --query-cache data/cal-query-cache \
  --fpath data/calibration.jsonl --split-manifest data/calibration.manifest.json \
  --output outputs/new-calibration-lock.json
```

New calibration is a new operating point; it does not alter the shipped configs or claim to reproduce their selected values.

## Retention and metric verification

```bash
python src/cebra.py retain --config configs/hotpotqa.json \
  --vectors data/vectors --query-cache data/test-query-cache \
  --fpath data/test-trajectories.jsonl --output outputs/retained.jsonl
python src/cebra.py evaluate --fpath outputs/retained.jsonl \
  --output outputs/retrieval-metrics.json
```

Retrieval Recall averages per-question support coverage, including empty contexts. AiC normalizes punctuation/articles and checks answer-in-context; `AiC-all` includes every question and `AiC-span` excludes yes/no answers. `K` counts unique retained chunk IDs. `Words` counts whitespace tokens over retained title and text. `evaluate` consumes stored trajectories; it does not invoke a reader or judge. QA, token cost and end-to-end runtime require their separately recorded model prompts, inference responses, and timing artifacts.

## Verification boundary

`python -m pytest -q` checks synthetic inputs and vectors, geometry and scalar formulas, mathematical properties, training logic, config/model hashes, BAOS decisions and the public CLI. It does not rerun paper GPU training, calibration, full test replay, QA generation or hosted API calls. Benchmark corpora, split files, frozen trajectories and full query/vector caches are not part of this artifact; exact paper-table reruns require those matching inputs.
