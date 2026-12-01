# CEBRA

### State-Aware Chunk Reduction for Efficient Context Construction in Multi-Hop RAG

CEBRA constructs compact reader contexts over **fixed multi-hop retrieval trajectories**. The public implementation follows the paper's trajectory-aware neural CAES and threshold-only BAOS: query/chunk/sub-query geometry is augmented with four online-observable trajectory scalars; a learned coverage model scores each candidate relative to the retained state.

- **CAES:** frozen `BAAI/bge-base-en-v1.5` embeddings, offline FP16 chunk-vector lookup, a `5382 → 384 → 384` coverage MLP, element-wise MaxPool state, and uniform facet weights.
- **Trajectory inputs:** zero-based round, within-round eligible rank, first unique position, and title-plus-text word count. No upstream relevance score or lexical parser feature is used.
- **BAOS:** one dataset-level retention threshold selected from 103 values on a held-out calibration split; no forced per-round retention.
- **Fixed pipeline:** candidate retrieval, upstream query updates and the reader are not changed by CEBRA.

![CEBRA trajectory-aware CAES and calibrated retention](assets/cebra-neural.svg)

## Quick start: synthetic CPU smoke

Use Python 3.11 and install the small CAES environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cebra.txt
python tools/smoke_example.py --output outputs/smoke-neural
```

The synthetic smoke example uses fictional trajectories and synthetic vectors to exercise `train → calibrate → retain → evaluate`. It requires no GPU, BGE download or reader/API access. The outputs are **not benchmark results** and cannot be used to reproduce the paper tables. Outputs must use new paths.

## Paper architecture

For normalized query, sub-query and chunk vectors `q`, `u`, and `c` with `d=768`, the interaction vector is

```text
[q, c, u, sqrt(d)(q⊙c), |q-c|, sqrt(d)(u⊙c), |u-c|, cos(q,c), cos(u,c)]
```

This contributes `7d+2=5378` values. Four normalized scalars are appended, yielding `7d+6=5382` inputs:

```text
[min(round,4)/4, 1/(1+eligible_rank), 1/(1+first_unique_position), log(1+title_text_words)/6]
```

Rounds, ranks and first-unique positions are zero-based. `TERMINATE` occurrences get a zero scalar vector and are ineligible for retention; repeated IDs reuse their first eligible unique position. The two-layer MLP (`Linear → ReLU → Linear → Sigmoid`) produces `p ∈ [0,1]^384` and has 2,214,912 trainable parameters. Gold support annotations supervise training only; inference inputs contain no oracle labels.

For a retained set `S`, CAES uses coordinate-wise maximum coverage `m(S)` and scores an occurrence by `mean(ReLU(p - m(S)))`. All candidates within a round are scored against the same round-entry state, which is updated at round end. A previously retained chunk ID receives exactly zero gain in later rounds. This construction gives normalized, monotone, submodular coverage and diminishing marginal gains for fixed occurrence representations.

## Locked paper models and operating points

| Evaluation dataset | CAES training source | Internal split | Recipe | `τ` |
|---|---|---:|---|---:|
| HotpotQA | 2WikiMultiHopQA (14,576 questions) | 13,118 / 1,458 | Round-entry MSE | 0.10 |
| 2WikiMultiHopQA | HotpotQA (4,811 questions) | 4,329 / 482 | Round-entry MSE + orthogonality `λ=0.002` | 0.0005 |
| MuSiQue | 2WikiMultiHopQA (14,576 questions) | 13,118 / 1,458 | Round-entry MSE | 0.01 |

The best epoch is selected by internal validation MSE. BAOS tries `F_strict`, then `F_recall`, then the full threshold grid. Each bundled threshold is the recorded Cal-only `F_strict` point with `B=3` as the reference budget, `δ=0.01`, and an empty-context gate. See [model provenance](models/README.md), [dataset configs](configs/), and the [reproduction contract](docs/reproducibility.md). The paper's held-out splits contain 1,000 calibration questions per dataset; HotpotQA additionally has 1,000 Dev and 5,311 Test questions, while 2Wiki and MuSiQue have 950 and 252 Test questions.

## Run a locked retention pass

Prepare the matching trajectory JSONL, a BGE-base FP16 chunk-vector store and a pinned FP32 query/sub-query cache. Those dataset assets are not bundled. Then run, for example:

```bash
python src/cebra.py retain \
  --config configs/hotpotqa.json \
  --vectors data/hotpotqa-vectors \
  --query-cache data/hotpotqa-query-cache \
  --fpath data/hotpotqa-test-trajectories.jsonl \
  --output outputs/hotpotqa-retained.jsonl

python src/cebra.py evaluate \
  --fpath outputs/hotpotqa-retained.jsonl \
  --output outputs/hotpotqa-retrieval-metrics.json
```

The `2wiki` and `musique` configs bind their own checkpoints and thresholds. `evaluate` reports retrieval/evidence and context-size metrics; it does not generate reader answers, judge QA, or calculate API cost. The CLI is not a substitute for the full upstream retrieval and reader pipeline.

## Data and reproduction boundary

The repository includes the method implementation, two paper checkpoints, locked calibration summaries, configs, synthetic smoke fixtures and tests. It does **not** redistribute benchmark corpora, frozen retrieval trajectories, full vector/query caches, LLM reader weights, hosted-API outputs or complete per-question experiment logs. Exact paper-table reproduction therefore requires the authors' matching split IDs and frozen trajectories in addition to the public benchmark data. See [reproducibility](docs/reproducibility.md) and [advanced integration notes](docs/advanced.md).

## Tests and anonymous artifact

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python tools/export_anonymous.py --output dist/CEBRA-anonymous.zip
```

The test suite checks model geometry, online scalar derivation, submodular properties, locked checkpoint/config contracts, BAOS behavior, CLI handling and synthetic end-to-end operation. It does not rerun the paper's GPU or reader experiments. Submit the explicit anonymous archive rather than a raw checkout: the exporter omits `.git`, local environments, research outputs and raw datasets. See [anonymous release boundaries](docs/anonymous-release.md).

## Code map

- `src/cebra_neural.py`: `7d+6` interaction features, the CAES model and round-level runtime.
- `src/cebra_training.py`: question-disjoint supervision, validation and training.
- `src/cebra_baos.py`: 103-point threshold calibration and replay.
- `src/cebra_vectors.py`: frozen BGE-base encoder, offline vector store and query cache.
- `src/cebra_data.py`: trajectory contract, output format and metrics.
- `configs/`, `models/`: paper operating points, converted checkpoints and provenance.

Historical retrieval/evaluation sources remain for compatibility and attribution; the public CEBRA CLI does not select a historical logistic-regression scorer.

## Citation and third-party terms

This artifact accompanies **CEBRA: State-Aware Chunk Reduction for Efficient Context Construction in Multi-Hop RAG**. The citation entry will be supplied after anonymous review. Code follows the [MIT license](LICENSE); see [NOTICE](NOTICE) and [third-party acknowledgments](docs/third-party.md). BGE, reader models and datasets retain their own terms. Built with Meta Llama 3.
