"""Section 4.4 protocol tests, independent of frozen publication hash gates."""
from copy import deepcopy
import inspect
import itertools
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cebra
import cebra_baos as baos


def candidate(tau, k, recall=.8, empty=0):
    return {"threshold": tau, "min_keep_per_iter": 0, "metrics": {
        "final_context_k": k, "recall": recall, "empty_final_context_count": empty}}


BUDGET = {"final_context_k": 3.0, "recall": .8, "empty_final_context_count": 2}


def test_exact_fixed_grid():
    grid = baos.threshold_grid()
    assert grid == [.0005, .001, .002, .005] + [i / 100 for i in range(1, 100)]
    assert len(grid) == len(set(grid)) == 103
    assert grid == sorted(grid)
    grid.clear()
    assert len(baos.threshold_grid()) == 103
    assert baos.BUDGET_REFERENCE == 3 and baos.RECALL_TOLERANCE == .01


@pytest.mark.parametrize("tau", [.0005, .001, .01, .99])
def test_inclusive_unrounded_threshold(tau):
    assert baos.keep_score(tau, tau)
    assert not baos.keep_score(math.nextafter(tau, 0), tau)
    assert baos.keep_score(math.nextafter(tau, 1), tau)
    # Serialization rounding must never be used to make the decision.
    score = tau - 1e-8
    assert round(score, 6) == tau
    assert not baos.keep_score(score, tau)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -.001, 1.001])
def test_invalid_scores_rejected(score):
    with pytest.raises(ValueError):
        baos.keep_score(score, .01)


@pytest.mark.parametrize("tau", [float("nan"), float("inf"), -.001, 1.001])
def test_invalid_thresholds_rejected(tau):
    with pytest.raises(ValueError):
        baos.keep_score(.5, tau)


@pytest.mark.parametrize("candidates,expected_tier,expected_tau", [
    # Budget closeness is considered only within the first nonempty tier.
    ([candidate(.01, 6, .8, 2), candidate(.02, 3, .8, 3)], "F_strict", .01),
    ([candidate(.01, 6, .8, 3), candidate(.02, 3, .2, 0)], "F_recall", .01),
    ([candidate(.01, 6, .2, 3), candidate(.02, 3, .1, 8)], "H", .02),
    # Recall and Empty constraints are inclusive at their boundaries.
    ([candidate(.01, 4, .79, 2), candidate(.02, 3, .78, 0)], "F_strict", .01),
])
def test_tier_priority_and_boundaries(candidates, expected_tier, expected_tau):
    selected = baos.choose_candidate(candidates, budget_metrics=BUDGET)
    assert selected["tier"] == expected_tier
    assert selected["threshold"] == expected_tau
    assert selected["relaxed_empty_gate"] == (expected_tier != "F_strict")


@pytest.mark.parametrize("candidates,expected_tau", [
    ([candidate(.01, 4, .95), candidate(.02, 3, .8)], .02),  # distance
    ([candidate(.01, 3, .8), candidate(.02, 3, .9)], .02),  # recall
    ([candidate(.01, 3, .8, 2), candidate(.02, 3, .8, 1)], .02),  # empty
    ([candidate(.01, 3), candidate(.02, 3)], .01),  # threshold
])
def test_tie_breaks_and_candidate_immutability(candidates, expected_tau):
    original = deepcopy(candidates)
    for permutation in itertools.permutations(candidates):
        selected = baos.choose_candidate(list(permutation), budget_metrics=BUDGET)
        assert selected["threshold"] == expected_tau
        selected["metrics"]["recall"] = -1
        assert candidates == original


def test_no_minimum_retention_mode_or_old_lock():
    point = candidate(.01, 3)
    assert baos.threshold_from_point({"threshold": .01}) == .01
    assert baos.threshold_from_point(point) == .01
    point["min_keep_per_iter"] = 1
    with pytest.raises(ValueError, match="unsupported"):
        baos.threshold_from_point(point)
    with pytest.raises(ValueError, match="unsupported"):
        baos.choose_candidate([point], budget_metrics=BUDGET)
    for function in (baos.replay_sample_calibrated, baos.replay_to_file_streaming,
                     baos.sweep_for_budget_match):
        parameters = inspect.signature(function).parameters
        assert "min_keep_per_iter" not in parameters
        assert "min_keep_values" not in parameters
        assert "mode" not in parameters


@pytest.mark.parametrize("candidates", [
    [], [candidate(.003, 3)], [candidate(.01, 3), candidate(.01, 4)],
    [candidate(.01, -1)], [candidate(.01, 3, float("nan"))],
    [candidate(.01, 3, 1.1)], [candidate(.01, 3, .8, -1)],
])
def test_malformed_candidates_rejected(candidates):
    with pytest.raises(ValueError):
        baos.choose_candidate(candidates, budget_metrics=BUDGET)


def test_recall_tolerance_not_tunable():
    with pytest.raises(ValueError, match="fixed"):
        baos.choose_candidate([candidate(.01, 3)], budget_metrics=BUDGET,
                              max_recall_drop=.02)


@pytest.mark.parametrize("with_samples", [False, True])
def test_symmetric_budget_distance_is_a_real_tie(with_samples):
    budget = {"final_context_k": 2.726, "recall": .8, "empty_final_context_count": 2}
    values = [candidate(.01, 2.724, .8), candidate(.02, 2.728, .9)]
    if with_samples:
        budget["samples"] = 1000
        for value in values:
            value["metrics"]["samples"] = 1000
    for permutation in itertools.permutations(values):
        selected = baos.choose_candidate(list(permutation), budget_metrics=budget)
        assert selected["threshold"] == .02 and selected["tier"] == "F_strict"


def test_decimal_recall_boundary_is_inclusive():
    budget = {"final_context_k": 3., "recall": .07, "empty_final_context_count": 2}
    selected = baos.choose_candidate([candidate(.01, 3., .06)], budget_metrics=budget)
    assert selected["tier"] == "F_strict"


def test_fractional_macro_recall_boundary_from_real_metric_aggregation():
    from cebra_data import retrieval_metrics
    def rows(full):
        return [{"query": "q", "oracle": ["a", "b", "c"], "0": {"docs": [
            {"id": key, "keep_for_qa": True} for key in ("abc" if i < full else "ab")]}}
            for i in range(1000)]
    reference = retrieval_metrics(rows(95))
    at_boundary = {"threshold": .01, "metrics": retrieval_metrics(rows(65))}
    # The mathematical drop is exactly 30/(3*1000)=.01, despite np.mean noise.
    assert baos.choose_candidate([at_boundary], budget_metrics=reference)["tier"] == "F_strict"
    below_boundary = {"threshold": .01, "metrics": retrieval_metrics(rows(64))}
    assert baos.choose_candidate([below_boundary], budget_metrics=reference)["tier"] == "H"


def test_numerical_equality_tolerance_does_not_relax_recall_policy():
    budget = {"final_context_k": 3., "recall": .8, "empty_final_context_count": 2}
    selected = baos.choose_candidate([candidate(.01, 3., .79 - 1e-8)], budget_metrics=budget)
    assert selected["tier"] == "H"


def test_candidate_question_counts_cannot_change_across_grid():
    budget = {**BUDGET, "samples": 1000}
    value = candidate(.01, 3.)
    value["metrics"]["samples"] = 999
    with pytest.raises(ValueError, match="question count"):
        baos.choose_candidate([value], budget_metrics=budget)


@pytest.mark.parametrize("extra", [
    ["--mode", "safe"], ["--min_keep_per_iter", "1"],
    ["--min_keep", "1"], ["--budget", "4"],
    ["--threshold_grid", "legacy_coarse"],
])
def test_public_cli_rejects_removed_or_nonprotocol_options(extra):
    with pytest.raises(SystemExit):
        cebra.parser().parse_args([
            "calibrate", "--model", "model.pt", "--fpath", "cal.jsonl", "--vectors", "vectors",
            "--split-manifest", "manifest.json", "--output", "out.json", *extra])


class PureRuntime:
    """Tiny pure-vector scorer with max state and cross-round ID masking."""
    caes_type = "neural_submodular"

    def __init__(self):
        self.entries, self.updates = [], []

    def prepare_question(self, sample):
        return {str(i): [(d["id"], tuple(d["p"])) for d in sample[str(i)]["docs"]]
                for i in range(4) if str(i) in sample}

    def instance_keys(self, prepared, round_key):
        return [(round_key, i) for i in range(len(prepared[round_key]))]

    def initial_state(self):
        return ((0., 0.), frozenset())

    def round_scores(self, prepared, keys, state):
        self.entries.append(state)
        m, seen = state
        return [0. if prepared[r][i][0] in seen else
                sum(max(p - v, 0.) for p, v in zip(prepared[r][i][1], m)) / 2
                for r, i in keys]

    def update_state(self, prepared, state, keys):
        self.updates.append(list(keys))
        m, seen = state
        for r, i in keys:
            chunk_id, p = prepared[r][i]
            m, seen = tuple(max(a, b) for a, b in zip(m, p)), seen | {chunk_id}
        return m, seen


def test_round_entry_state_no_topup_and_duplicate_mask(monkeypatch):
    def doc(key, p, label="<CONTINUE>"):
        return {"id": key, "p": p, "label": label, "info": "next query"}

    row = {"query": "original question", "oracle": ["unused-gold"],
           "0": {"query": "first query", "docs": [doc("a", [.8, 0]),
                  doc("b", [0, .8]), doc("stop", [1, 1], "<TERMINATE>")]},
           "1": {"query": "second query", "docs": [doc("a", [1, 1]), doc("c", [.9, .9])]},
           "2": {"query": "empty round", "docs": []}}
    runtime = PureRuntime()
    result = baos.replay_sample_calibrated(deepcopy(row), model=runtime, threshold=.4)
    assert [d["keep_for_qa"] for d in result["0"]["docs"]] == [True, True, False]
    assert [d["keep_for_qa"] for d in result["1"]["docs"]] == [False, False]
    assert result["1"]["docs"][0]["chain_marginal_score"] == 0.
    assert result["1"]["docs"][0]["use_for_next_query"] is True
    assert runtime.entries[0] == ((0., 0.), frozenset())
    assert runtime.entries[1] == ((.8, .8), frozenset({"a", "b"}))
    assert runtime.entries[2] == runtime.entries[1]
    assert runtime.updates == [[("0", 0), ("0", 1)], [], []]


def test_neural_score_alignment_rejected():
    class BadRuntime(PureRuntime):
        def round_scores(self, *args):
            return []
    row = {"0": {"docs": [{"id": "a", "p": [1, 1]}]}}
    with pytest.raises(ValueError, match="align"):
        baos.replay_sample_calibrated(row, model=BadRuntime(), threshold=.01)


def test_fixed_b3_reference_and_persistent_representation_cache(tmp_path):
    from cebra_data import budget_only_replay
    row = {"query": "sample question", "oracle": ["a"], "0": {"docs": [
        {"id": key, "p": [.6,.6], "text": f"sample {key}", "label": "<FINISH>"} for key in "abcd"]}}
    clean, budget = tmp_path / "calibration.jsonl", tmp_path / "budget.jsonl"
    clean.write_text(json.dumps(row) + "\n")
    budget.write_text(json.dumps(budget_only_replay(deepcopy(row), 4)) + "\n")
    model = PureRuntime()
    with pytest.raises(ValueError, match="B=3"):
        baos.sweep_for_budget_match(clean, budget, model=model)
    budget.write_text(json.dumps(budget_only_replay(deepcopy(row), 3)) + "\n")
    result = baos.sweep_for_budget_match(clean, budget, model=model)
    assert len(result["candidates"]) == 103
    assert result["budget_only_metrics"]["final_context_k"] == 3
    assert all(c["min_keep_per_iter"] == 0 for c in result["candidates"])
    assert result["candidates"][-1]["metrics"]["empty_final_context_count"] == 1


def test_replay_output_never_overwritten(tmp_path):
    path = tmp_path / "existing.jsonl"
    path.write_text("unchanged")
    with pytest.raises(ValueError, match="already exists"):
        baos.replay_to_file_streaming(path, model=None, threshold=.01, output_path=path)
    assert path.read_text() == "unchanged"
