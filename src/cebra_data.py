"""Trajectory I/O and supporting-evidence metrics, independent of any scorer.

Chunk IDs are opaque vector-lookup keys. Only oracle coverage splits a merged
ID on ``//``, matching the frozen retrieval evaluation protocol.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import string

import numpy as np

CONTINUE_TAG = "<CONTINUE>"
FINISH_TAG = "<FINISH>"
TERMINATE_TAG = "<TERMINATE>"
REPLAY_FIELDS = {"keep_for_qa", "use_for_next_query", "chain_marginal_score",
                 "retention_score", "retention_features", "cmrg_features"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def question_id(sample):
    return str(sample.get("question_id", sample.get("id", "")))


def question_text(sample):
    return str(sample.get("query", sample.get("question", "")))


def subquery(sample, round_key):
    # An explicit empty query is NOT replaced by the original question.
    return str(sample[str(round_key)].get("query", question_text(sample)))


def occurrences(sample):
    return [(str(t), j, doc) for t in range(4)
            for j, doc in enumerate(sample.get(str(t), {}).get("docs", []))]


def iter_docs(sample):
    for _, _, doc in occurrences(sample):
        yield doc


def load_rows(path, *, gold=False):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Row {number} must be an object.")
            if not isinstance(row.get("query", row.get("question")), str):
                raise ValueError("An original query string is required.")
            if gold and not isinstance(row.get("oracle"), list):
                raise ValueError("Training/calibration requires an explicit oracle list.")
            keys = sorted(int(k) for k in row if k.isdigit())
            if keys != list(range(len(keys))) or len(keys) > 4:
                raise ValueError("Trajectory rounds must be contiguous keys 0..3.")
            for t in keys:
                entry = row[str(t)]
                if not isinstance(entry, dict) or not isinstance(entry.get("docs"), list):
                    raise ValueError("Each round requires a docs list.")
                if "query" in entry and not isinstance(entry["query"], str):
                    raise ValueError("A round query must be a string (empty is allowed).")
                for doc in entry["docs"]:
                    if not isinstance(doc, dict) or not doc.get("id"):
                        raise ValueError("Each candidate requires a nonempty id.")
                    if "label" in doc and doc["label"] not in {CONTINUE_TAG, FINISH_TAG, TERMINATE_TAG}:
                        raise ValueError("Unrecognized upstream label.")
            rows.append(row)
    if not rows:
        raise ValueError("Input contains no questions; individual empty contexts are supported.")
    return rows


def clean_sample(sample, removed_counts=None):
    clean = deepcopy(sample)
    for doc in iter_docs(clean):
        for field in REPLAY_FIELDS:
            if field in doc:
                if removed_counts is not None:
                    removed_counts[field] = removed_counts.get(field, 0) + 1
                del doc[field]
    return clean


def gamma(chunk_id, gold):
    return set(str(chunk_id).split("//")) & gold


def coverage(ids, gold):
    hits = set().union(*(gamma(key, gold) for key in ids)) if ids else set()
    return len(hits) / len(gold) if gold else 0.0


def delta(chunk_id, kept_ids, gold):
    return coverage(set(kept_ids) | {chunk_id}, gold) - coverage(kept_ids, gold)


def extract_final_chunks(sample):
    explicit = any("keep_for_qa" in doc for doc in iter_docs(sample))
    chunks, seen, raw, duplicates = [], set(), 0, 0
    for doc in iter_docs(sample):
        keep = bool(doc["keep_for_qa"]) if explicit and "keep_for_qa" in doc else doc.get("label") != TERMINATE_TAG
        if not keep:
            continue
        raw += 1
        key = str(doc.get("id") or doc.get("text") or "")
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        chunks.append(doc)
    return chunks, raw, duplicates


def budget_only_replay(sample, budget=3):
    """The original first-B distinct eligible chunks reference, not a CAES cap."""
    if budget < 1:
        raise ValueError("Budget must be positive.")
    keys = []
    for doc in iter_docs(sample):
        key = str(doc["id"])
        if doc.get("label") != TERMINATE_TAG and key not in keys:
            keys.append(key)
            if len(keys) >= budget:
                break
    seen = set()
    # Match the historical mark_keep_fields semantics exactly, including IDs
    # appearing more than once with different upstream eligibility labels.
    for doc in iter_docs(sample):
        key = str(doc["id"])
        keep = key in keys and key not in seen
        if keep:
            seen.add(key)
        doc["keep_for_qa"] = keep
        doc["use_for_next_query"] = bool(doc.get("label") == CONTINUE_TAG and str(doc.get("info", "")).strip())
        doc["retention_score"] = 1.0
    return sample


def prompt_signature(sample):
    chunks, _, _ = extract_final_chunks(sample)
    return {"query": question_text(sample), "context": [
        {key: str(doc.get(key, "")) for key in ("id", "title", "text")} for doc in chunks]}


def retrieval_metrics(rows):
    recalls, sizes, raw_counts, words, full = [], [], [], [], []
    chars, aic, span = [], [], []
    answers_available = all("answer" in sample for sample in rows)
    duplicates, empty = 0, 0
    def normalize(text):
        text = "".join(" " if ch in string.punctuation else ch for ch in text.lower())
        return re.sub(r"\s+", " ", re.sub(r"\b(a|an|the)\b", " ", text)).strip()
    for sample in rows:
        chunks, raw, dup = extract_final_chunks(sample)
        gold = {str(x) for x in sample.get("oracle_ids", sample.get("oracle", []))}
        value = coverage({str(doc["id"]) for doc in chunks}, gold)
        recalls.append(value)
        full.append(bool(gold) and value == 1.0)
        sizes.append(len(chunks))
        raw_counts.append(raw)
        text = " ".join(" ".join(str(doc.get(field, "")) for field in ("title", "text")
                                 if doc.get(field, "")) for doc in chunks)
        words.append(len(text.split()))
        chars.append(len(text))
        answer = normalize(str(sample.get("answer", "")))
        hit = int(bool(answer and answer in normalize(text)))
        aic.append(hit)
        if answer not in {"yes", "no"}:
            span.append(hit)
        duplicates += dup
        empty += not chunks
    mean = lambda x: float(np.mean(x)) if x else 0.0
    return {"samples": len(rows), "recall": mean(recalls), "full_cov": mean(full),
            "final_context_k": mean(sizes), "raw_kept_count": mean(raw_counts),
            "words": mean(words), "mean_words": mean(words), "mean_chars": mean(chars),
            "aic_all": mean(aic) if answers_available else None,
            "aic_span": mean(span) if answers_available and span else None,
            "span_samples": len(span) if answers_available else None,
            "yesno_samples": len(rows)-len(span) if answers_available else None,
            "duplicate_ratio": duplicates / max(sum(raw_counts), 1),
            "empty_final_context_count": int(empty)}
