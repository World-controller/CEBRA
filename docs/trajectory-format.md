# Trajectory and vector formats

One UTF-8 JSON object per question, with up to four contiguous rounds `"0"` ... `"3"`:

```json
{
  "question_id": "question-1",
  "query": "Which county contains Cedar Town?",
  "oracle": ["document-1"],
  "0": {
    "query": "Cedar Town county",
    "docs": [{"id": "document-1", "title": "Cedar Town",
              "text": "Cedar Town is located in Amber County.",
              "label": "<CONTINUE>", "info": "Amber County"}]
  }
}
```

This is fictional text. `id` is also accepted as the question identifier; `question` is accepted as the original query. Question IDs must be nonempty/unique for training and calibration. Round query defaults to the original question only when **missing**; an explicitly empty string remains empty before `BGE_PREFIX` is added. Empty document lists are supported, empty datasets are rejected.

Each candidate requires a nonempty opaque `id` with an exact FP16 vector-index entry. The full ID, including any `//`, is used for vector lookup and cross-round duplication checks. Only Oracle coverage splits compound IDs.

`oracle` is required for supervision/calibration and is not read by the inference runtime. `evaluate` also accepts `oracle_ids`. Labels and `info` are **not neural features**. If upstream labels exist, they must be `<CONTINUE>`, `<FINISH>` or `<TERMINATE>`: TERMINATE candidates are ineligible for retention, while all candidates are included in training. With no label, a candidate is eligible. `info` is used only to preserve the upstream query-update flag. Candidate order/round membership is never reordered or learned.

Retention adds `keep_for_qa`, `use_for_next_query`, and `chain_marginal_score`. The threshold compares the full score before the six-decimal diagnostic serialization. Stale retention fields are cleared. All candidates share a round-entry state and retained occurrence representations update the MaxPool state at round end. The same retained chunk ID is masked to exactly zero in later rounds. The final reader context deduplicates opaque IDs.

Chunk stores contain `metadata.json`, `ids.json`, `vectors.npy`; query stores contain `READY.json`, `text_index.json`, `query_subquery_vectors.npy`. See [encoding and training contracts](reproducibility.md). Existing stores are opened read-only; preparation is always explicit.

Every retained JSONL has a `.meta.json` sidecar with input/output and model hashes, the locked threshold and protocol, encoding architecture, question count and synthetic-vector status. Keep that metadata with the replay. Never pass supporting annotations to a downstream reader.
