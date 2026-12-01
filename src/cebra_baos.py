"""Public, threshold-only BAOS (Section 4.4).

The historical evaluation engines remain byte-for-byte frozen. This module is
the public calibration and inference policy; it never forces a retained chunk.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any

from cebra_data import REPLAY_FIELDS, clean_sample, iter_docs

THRESHOLDS = (0.0005, 0.001, 0.002, 0.005) + tuple(i / 100 for i in range(1, 100))
DEFAULT_THRESHOLDS = ",".join(map(str, THRESHOLDS))
RECALL_TOLERANCE = 0.01
BUDGET_REFERENCE = 3
PROTOCOL = "pure_threshold_v1"



def threshold_grid() -> list[float]:
    return list(THRESHOLDS)


def _finite(value: Any, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def validate_threshold(threshold: float) -> float:
    threshold = _finite(threshold, "threshold")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0, 1].")
    return threshold


def keep_score(score: float, threshold: float) -> bool:
    """The complete BAOS decision on an eligible candidate: score >= tau."""
    threshold = validate_threshold(threshold)
    score = _finite(score, "score")
    if not 0 <= score <= 1:
        raise ValueError("CAES score must lie in [0, 1].")
    return score >= threshold


def threshold_from_point(point: dict) -> float:
    # Old zero-floor artifact metadata is readable, but not a runtime mode.
    if point.get("min_keep_per_iter", 0) != 0:
        raise ValueError("Minimum-per-round retention is unsupported; recalibrate with pure-threshold BAOS.")
    threshold = validate_threshold(point["threshold"])
    if threshold not in THRESHOLDS:
        raise ValueError("A locked operating point must use the 103-point threshold grid.")
    return threshold


def choose_candidate(
    candidates: list[dict[str, Any]], *, budget_metrics: dict[str, Any],
    max_recall_drop: float = RECALL_TOLERANCE,
) -> dict[str, Any]:
    """F_strict -> F_recall -> H; then |K-K_ref|, -Recall, Empty, tau.

    No candidate is mutated. Nonzero minimum-retention metadata is rejected rather
    than silently reinterpreted as an outcome of the pure-threshold policy.
    """
    if not candidates:
        raise ValueError("At least one threshold candidate is required.")
    if max_recall_drop != RECALL_TOLERANCE:
        raise ValueError("The public BAOS recall tolerance is fixed at 0.01.")
    reference_k = _finite(budget_metrics["final_context_k"], "K_ref")
    reference_recall = _finite(budget_metrics["recall"], "R_ref")
    reference_empty = _finite(budget_metrics["empty_final_context_count"], "E_ref")
    if reference_k < 0 or reference_empty < 0 or not 0 <= reference_recall <= 1:
        raise ValueError("Invalid Budget-only reference metrics.")
    thresholds = set()
    for candidate in candidates:
        threshold = threshold_from_point(candidate)
        if threshold not in THRESHOLDS or threshold in thresholds:
            raise ValueError("Candidates must have unique thresholds from the 103-point grid.")
        thresholds.add(threshold)
        values = candidate["metrics"]
        k = _finite(values["final_context_k"], "K")
        recall = _finite(values["recall"], "Recall")
        empty = _finite(values["empty_final_context_count"], "Empty")
        if k < 0 or empty < 0 or not 0 <= recall <= 1:
            raise ValueError("Invalid candidate metrics.")
    # Use the stated decimal tolerance, not a subtraction rounded above a
    # candidate exactly at the inclusive recall boundary.
    floor = Decimal(str(reference_recall)) - Decimal(str(RECALL_TOLERANCE))
    # Macro means involving 1/3 or other fractions can land one ULP below the
    # exact inclusive boundary. This fixed numerical-equality tolerance is not
    # a second recall allowance and is many orders below one question's effect.
    recall_feasible = [c for c in candidates
                       if Decimal(str(c["metrics"]["recall"])) >= floor
                       or math.isclose(c["metrics"]["recall"], float(floor), rel_tol=0., abs_tol=1e-12)]
    strict = [c for c in recall_feasible if c["metrics"]["empty_final_context_count"] <= reference_empty]
    if strict:
        tier, pool = "F_strict", strict
    elif recall_feasible:
        tier, pool = "F_recall", recall_feasible
    else:
        tier, pool = "H", candidates
    n = budget_metrics.get("samples")
    if n is not None:
        if not isinstance(n, int) or n < 1 or any(c["metrics"].get("samples") != n for c in candidates):
            raise ValueError("All calibration candidates must share the reference question count.")
        # Mean K is an integer total divided by the SAME N. Integer distance
        # preserves true ties such as 2.724/2.728 around K_ref=2.726 (N=1000).
        distance = lambda c: abs(round(c["metrics"]["final_context_k"] * n) - round(reference_k * n))
    else:
        distance = lambda c: abs(Decimal(str(c["metrics"]["final_context_k"])) - Decimal(str(reference_k)))
    selected = min(pool, key=lambda c: (
        distance(c),
        -c["metrics"]["recall"], c["metrics"]["empty_final_context_count"], c["threshold"],
    ))
    # The constant zero field is compatibility metadata, never a selectable mode.
    return {**deepcopy(selected), "min_keep_per_iter": 0, "tier": tier,
            "relaxed_empty_gate": tier != "F_strict"}


def replay_sample_calibrated(sample: dict, *, model: Any, threshold: float) -> dict:
    """Score every occurrence against one round-entry state; update at round end.

    Upstream labels govern eligibility/query updates only, never neural scores.
    No minimum retention, forced keep, rank fallback, or within-round reselection.
    """
    from cebra_data import CONTINUE_TAG, TERMINATE_TAG
    threshold = validate_threshold(threshold)
    if getattr(model, "caes_type", None) != "neural_submodular":
        raise ValueError("Public BAOS requires the trajectory-aware neural CAES runtime.")
    prepared, state = model.prepare_question(sample), model.initial_state()
    for index in range(4):
        key = str(index)
        if key not in sample:
            break
        docs = sample[key].get("docs", [])
        keys = model.instance_keys(prepared, key)
        scores = model.round_scores(prepared, keys, state)
        if len(keys) != len(docs) or len(scores) != len(docs):
            raise ValueError("Neural scores/keys must align with all round candidates.")
        retained_keys = []
        for instance, chunk, score in zip(keys, docs, scores):
            accepted = keep_score(float(score), threshold)
            label = chunk.get("label")
            keep = label != TERMINATE_TAG and accepted
            chunk["keep_for_qa"] = bool(keep)
            chunk["use_for_next_query"] = bool(label == CONTINUE_TAG and str(chunk.get("info", "")).strip())
            chunk["chain_marginal_score"] = round(float(score), 6)
            if keep:
                retained_keys.append(instance)
        state = model.update_state(prepared, state, retained_keys)
    return sample


def calibrate_rows(rows, *, model, budget_rows=None):
    """Exhaustive 103-point Cal-only sweep; reuse cached p across grid points."""
    from cebra_data import budget_only_replay, retrieval_metrics, prompt_signature
    if not rows:
        raise ValueError("Nonempty calibration rows required.")
    expected = [budget_only_replay(deepcopy(row), BUDGET_REFERENCE) for row in rows]
    if budget_rows is not None and budget_rows != expected:
        raise ValueError("Budget reference must be the same calibration rows replayed with B=3.")
    budget_rows = expected
    reference = retrieval_metrics(budget_rows)
    candidates = []
    for threshold in THRESHOLDS:
        replayed = [replay_sample_calibrated(deepcopy(row), model=model, threshold=threshold) for row in rows]
        candidates.append({"threshold": threshold, "min_keep_per_iter": 0,
                           "metrics": retrieval_metrics(replayed),
                           "changed_rows_vs_budget_only": sum(
                               prompt_signature(a) != prompt_signature(b)
                               for a, b in zip(budget_rows, replayed))})
    return {"sweep_samples": len(rows), "budget_only_metrics": reference,
            "candidates": candidates, "selected": choose_candidate(candidates, budget_metrics=reference)}


def sweep_for_budget_match(clean_eval_path: Path, budget_path: Path, *, model: Any,
                           max_recall_drop: float = RECALL_TOLERANCE,
                           sweep_limit: int | None = None) -> dict[str, Any]:
    from cebra_data import load_rows
    if max_recall_drop != RECALL_TOLERANCE:
        raise ValueError("The public BAOS recall tolerance is fixed at 0.01.")
    rows = load_rows(clean_eval_path, gold=True)[:sweep_limit]
    budget = load_rows(budget_path, gold=True)[:sweep_limit]
    return {"sweep_limit": sweep_limit, **calibrate_rows(rows, model=model, budget_rows=budget)}


def replay_to_file_streaming(clean_eval_path: Path, *, model: Any, threshold: float,
                             output_path: Path, skip_existing: bool = False) -> None:
    from cebra_data import load_rows, write_rows
    if output_path.exists():
        if skip_existing and output_path.stat().st_size:
            return
        raise ValueError("Replay output already exists; choose a new path.")
    write_rows(output_path, (replay_sample_calibrated(clean_sample(row), model=model, threshold=threshold)
                            for row in load_rows(clean_eval_path)))
