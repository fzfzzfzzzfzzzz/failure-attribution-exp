from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_edge import Link
from p5_union_pilot import candidate_pools, choose_review, supported_paths


def test_protection_and_evidence_gate_keep_p3_unless_review_is_authorized():
    candidates = ["a", "b", "c", "d"]
    links = [Link("a", "e", .4, ("phrase_reuse",)), Link("d", "e", .8, ("round_dispatch",))]
    paths = supported_paths(candidates, links, {"a": "e", "d": "e"}, "e")
    assert set(paths) == {"d"}
    scores = {"a": .34, "d": .68}
    pools, route = candidate_pools(candidates, {"a": .70, "b": .14, "c": .10, "d": .06}, scores, paths, "a")
    assert route == "protected"
    assert pools["union"] == candidates and pools["effective_union"] == ["a"]
    pools, route = candidate_pools(candidates, {"a": .69, "b": .14, "c": .10, "d": .07}, scores, paths, "a")
    assert route == "review" and pools["effective_union"] == candidates
    assert candidate_pools(candidates, {"a": .69, "b": .14, "c": .10, "d": .07}, scores, {}, "a")[1] == "no_concrete_challenger"


def test_unconfident_review_retains_the_base_candidate():
    assert choose_review("a", {"choice": "d", "probabilities": {"a": .40, "b": .08, "d": .52}}) == "a"
    assert choose_review("a", {"choice": "d", "probabilities": {"a": .30, "b": .10, "d": .60}}) == "d"
