# CEBRA

### State-Aware Chunk Reduction for Efficient Context Construction in Multi-Hop RAG

CEBRA builds compact reader contexts on **fixed retrieval trajectories**. The public default is the VLDB pure-vector neural CAES with threshold-only BAOS. No hand-engineered lexical features, upstream label features, or logistic-regression scorer are used by this entry point.

- **CAES:** frozen `BAAI/bge-base-en-v1.5` (768 dimensions), query/subquery retrieval prefix, offline FP16 chunk lookup, `5378 → 384 → 384` coverage MLP, MaxPool evidence state, uniform `1/384` weights and ReLU marginal gains. Already retained chunk IDs receive zero gain in later rounds.
- **BAOS:** 103 thresholds, `F_strict → F_recall → H`, and no forced per-round retention.
- **Fixed upstream/downstream:** original retrieval, candidate eligibility, query updates and reader prompts are not learned or changed by CEBRA. Upstream labels are never CAES inputs.

![Pure-vector neural CAES and threshold-only BAOS](assets/cebra-neural.svg)

## Quick start: CPU-only execution example

Unpack the anonymous code archive and enter its `CEBRA/` directory. Use Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cebra.txt
python tools/smoke_example.py --output outputs/smoke-neural
```

This is a **synthetic smoke example**: fictional questions, random normalized vectors, and a newly trained tiny-run MLP. It exercises `train → calibrate → retain → evaluate` without downloading BGE, using a GPU, or calling an API. It is **not a benchmark result**. Its metadata explicitly marks synthetic vectors; do not use these caches for paper reproduction. Outputs must be new paths.

## The pure-vector model

Let normalized frozen query, round subquery and chunk embeddings be `q`, `u`, `c`, with `d=768`. The state-independent geometric input is

```text
[q, u, c, sqrt(d) q*c, |q-c|, sqrt(d) u*c, |u-c|, cos(q,c), cos(u,c)]
```

It has `7d+2 = 5378` dimensions. A two-layer MLP (`Linear → ReLU → Linear → Sigmoid`) produces `p ∈ [0,1]^384`. The active MLP has **2,213,376** trainable parameters; the encoder is always frozen and the uniform weight vector has no trainable mapping.

```text
m(S) = coordinatewise_max({p_j : j in S}),  m(empty) = 0
F(S) = sum_k m_k(S) / 384
g(c | S) = sum_k ReLU(p_c,k - m_k(S)) / 384
```

For fixed occurrence representations, `F` is normalized, monotone and submodular (Proposition 1), and gains are in `[0,1]`. A separate cross-round ID mask sets the gain to zero if the same chunk ID has already been kept, even if its new subquery changes its representation. All candidates in a round share the **round-entry** state; the state updates once, at the end of that round.

## Commands and data

| Command | Inputs | Outputs |
|---|---|---|
| `encode-chunks` | Corpus `id/title/text` | Offline FP16 block vectors |
| `encode-queries` | Explicitly supplied trajectories | Prefix-isolated FP32 query/subquery cache |
| `train` | Training trajectories and frozen vectors/cache | Best neural checkpoint, epoch logs, internal validation/reload checks |
| `calibrate` | Calibration-only trajectories, manifest and model | All 103 candidates and locked operating point |
| `retain` | Trajectories, vectors and model + lock/config | Compatible retention JSONL |
| `evaluate` | Retained trajectories with oracle annotations | Recall, Full-Cov, K, Words, Empty, Dup-Rate |

`python src/cebra.py <command> --help` documents every argument. No spaCy, scikit-learn, rank features or metadata scaler is required for these commands. See [reproducibility](docs/reproducibility.md), [trajectory format](docs/trajectory-format.md), and [advanced reader/upstream integration](docs/advanced.md).

### Training recipes

Both use question-level 90%/10% internal splits, seed 42, AdamW (`lr=0.001`, `weight_decay=0.0001`), 20 epochs, and a batch size of 32 questions. No external calibration/evaluation data is used for checkpoint selection.

```bash
# Default: unweighted continuous-gain MSE, Oracle round-entry snapshots.
python tools/train_caes_neural.py --fpath data/train.jsonl \
  --vectors data/vectors --query-cache data/train-query-cache \
  --output outputs/default-training

# Optional collapse-stabilizing recipe: sequential Oracle teacher forcing + cosine penalty.
python tools/train_caes_neural.py --fpath data/train.jsonl \
  --vectors data/vectors --query-cache data/train-query-cache \
  --oracle-update sequential --orth-lambda 0.02 \
  --output outputs/stable-training
```

The cosine penalty averages only same-question positive pairs covering **disjoint nonempty gold sets**, not aliases of one gold fact. Oracle state tensors are not detached. The stable recipe changes **training only**; validation and inference stay round-entry. Both recipes select `best.pt` by the smallest unweighted internal `val_mse`, matching the locked sequential+orth reference. Validation orthogonality and gold cosine are logged separately; neither is the selection objective. See the [exact training contract](docs/reproducibility.md#training-contract).

### Threshold-only BAOS

`H = {0.0005, 0.001, 0.002, 0.005} ∪ {0.01, 0.02, ..., 0.99}`. Measure `(K_ref, R_ref, E_ref)` on calibration data with Budget-only `B=3`. With `delta=0.01`, use the first nonempty set:

1. `F_strict`: `Recall >= R_ref - delta` and `Empty <= E_ref`.
2. `F_recall`: `Recall >= R_ref - delta`.
3. `H`: all thresholds.

Minimize `abs(K-K_ref)`, breaking ties by **higher Recall → fewer Empty → lower threshold**. An eligible candidate is retained iff `gain >= threshold` (before score serialization rounding). A round with no qualifying candidate retains nothing. There are no `base/safe` modes, top-ups or minimum-retention CLI flags. **B=3 is a calibration reference, not a per-question CEBRA cap.**

### Bundled neural models and locked points

| Evaluation dataset | Neural training source/recipe | Threshold | Cal tier |
|---|---|---:|---|
| HotpotQA | 14,576 2WikiMultiHopQA questions; default round-entry MSE | 0.0005 | `F_strict` |
| 2WikiMultiHopQA | 4,811 HotpotQA questions; sequential + orth 0.02 | 0.001 | `F_strict` |
| MuSiQue | Same HotpotQA transfer model | 0.001 | `F_strict` |

The [model artifacts](models/README.md) contain unchanged coverage tensors converted from the locked final neural checkpoints, without unused mappings or private paths. Dataset configs bind those neural tensors and the 103-point zero-minimum Cal-only selection. Large encoder weights, corpora and private experiment outputs are not bundled. Exact experiments additionally need the published-protocol split IDs and fixed trajectories, not arbitrary benchmark subsets.

## Tests and anonymous distribution

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python tools/export_anonymous.py --output dist/CEBRA-anonymous.zip
```

The exporter excludes Git metadata, local environments, caches, experiment outputs, old scorer weights and old architecture images. **Submit that archive, not a zip of the working checkout**: local Git configuration/history is not anonymized or rewritten. No repository URL identifying the submitting authors is embedded in this documentation. See [anonymous release boundaries](docs/anonymous-release.md).

## Code map

- [`src/cebra.py`](src/cebra.py): public CLI; no historical scorer fallback.
- [`src/cebra_neural.py`](src/cebra_neural.py): geometric MLP, checkpoint contract and instance state.
- [`src/cebra_vectors.py`](src/cebra_vectors.py): frozen encoder and read-only caches.
- [`src/cebra_training.py`](src/cebra_training.py): Oracle supervision, MSE and optional orthogonality.
- [`src/cebra_baos.py`](src/cebra_baos.py): the 103-point, three-tier pure-threshold policy.
- [`src/cebra_data.py`](src/cebra_data.py): shared trajectory I/O, B=3 reference and metrics.
- [`tests/`](tests/): mathematical, training, CLI, policy and publication checks.

Historical retrieval/evaluation modules are retained for attribution and provenance; they are not imported by the public CAES/BAOS path. Their older policies do not define the current method.

## Paper and third-party terms

This anonymous artifact accompanies **CEBRA: State-Aware Chunk Reduction for Efficient Context Construction in Multi-Hop RAG**. Identifying bibliographic metadata will be provided after the anonymous review phase.

Code follows the [MIT license](LICENSE). Existing third-party copyright and license notices are preserved; see [acknowledgments](docs/third-party.md) and [NOTICE](NOTICE). BGE, reader models and datasets retain their own terms. Data sources: [HotpotQA](https://hotpotqa.github.io/), [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop), [MuSiQue](https://github.com/StonyBrookNLP/musique).

Built with Meta Llama 3.
