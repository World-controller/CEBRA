# Advanced data, retrieval and reader setup

The public `src/cebra.py` path is pure-vector neural CAES with three-tier threshold-only BAOS. The retained historical evaluation scripts and upstream retriever have separate dependencies; they are not selected automatically by that CLI.

## Dataset bindings

The HotpotQA scorer uses 14,576 2WikiMultiHopQA training trajectories, with a 90/10 question-level internal split. The shared 2WikiMultiHopQA/MuSiQue transfer scorer uses 4,811 HotpotQA validation-derived training trajectories with the sequential+orth recipe and its own internal 90/10 split. The latter is not described as the official HotpotQA train split.

The experiment protocol uses 1,000 calibration questions per dataset. HotpotQA additionally uses 1,000 development questions; final evaluation sizes are 5,311 / 950 / 252. Standard dataset downloads alone do not recreate those frozen subsets, trajectories or vector ID mappings. Obtain them separately under the source datasets' terms; they are not redistributed in this anonymous code package.

## Optional upstream retrieval

Compatibility sources retain Contriever-MSMARCO and DeBERTa-v3-large for retrieval and labeler/filter processing. The actual corpus extractor is `src/retrievers/multihop_data_extrator.py` (historical spelling preserved). Commands are `src/efficientrag_retrieve.py` and `src/efficientrag_qa.py`. Inspect configuration/model paths and current hardware before running them.

Use a separate environment for the inherited `requirements.txt` (GPU/service dependencies). It is not the pure-vector core dependency set. `requirements-nlp.txt` exists only for optional historical lexical baselines; the public CAES does not load spaCy or scikit-learn. Existing synthesized data can be reused under its terms; CEBRA does not require rerunning the original 70B synthesis pipeline.

Historical `src/evaluation/cmrg_calibrated.py`, `run_four_configs.py` and related modules remain byte-preserved reference code. Their feature-based scoring, safe-mode policies and old sweep logic are not the current paper implementation. For the current model and policy use only the `cebra_*` modules and public CLI.

## Reader integration

Use `cebra_data.extract_final_chunks(sample)[0]` to build the distinct retained passages in original order. Send only the original question plus retained title/text to a reader, not `oracle` annotations or upstream labels.

The experiments use Meta-Llama-3-8B-Instruct on CUDA and Llama-3.3-70B-Instruct through hosted APIs, under their own licenses. No reader weights, running services or ready-to-run hosted-70B integration are bundled by the lightweight CLI. Record the exact prompt, model revision, decoding settings, environment, generated answer and judge provenance separately.

Retrieval Recall/Full-Cov and context size are not QA EM/F1/accuracy. Runtime measured with cached query embeddings is not online encoding or end-to-end reader latency. `evaluate` never generates answers, judge labels or API costs.

## Privacy and scope

Keep credentials and deployment details outside the repository. The release exporter excludes local outputs, Git history/configuration and old scorer binaries. Do not submit a raw workspace or `.git` as an anonymous artifact; see [anonymous packaging](anonymous-release.md).
