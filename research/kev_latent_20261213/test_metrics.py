"""Evaluation fixtures use invented IDs only. No real labels or checkpoints."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from . import metrics
else:
    import metrics


def sample(q, initial, final):
    def scores(choice):
        return [float(i == choice) for i in "abc"]

    values = scores(final)
    return dict(qid=q, order=list("abc"), tokens=3000,
                rounds=[scores(initial), values],
                shuffle=dict(order=list("cab"), logits=[values[2], *values[:2]]),
                delete=dict(order=list("ab"), logits=values[:2]))


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.labels = {"x": dict(group="g", gold=["a"], benchmark="code"),
                       "y": dict(group="g", gold=["a", "b"], strict_gold=["a"], benchmark="qa")}
        self.preds = {
            "tree": {-1: [dict(sample("x", "a", "a"), shuffle=None, delete=None),
                          dict(sample("y", "c", "c"), shuffle=None, delete=None)]},
            "A": {41: [sample("x", "a", "c"), sample("y", "c", "b")],
                  42: [sample("y", "c", "a"), sample("x", "a", "a")]}}

    def score(self):
        return metrics.evaluate(self.preds, self.labels, self.path)

    def test_multi_gold_and_paired_transitions(self):
        result = self.score()
        self.assertIsNone(result["tree"]["delete_accuracy"])
        a = result["A"]
        self.assertEqual(a["groups"], 1)
        self.assertEqual(a["strict_accuracy"], .5)
        self.assertEqual(a["round_accuracy"], [.5, .75])
        self.assertEqual((a["delta_pp"], a["low_pp"], a["high_pp"]), (25, 25, 25))
        self.assertEqual((a["cw"], a["wc"]), (.5, 1))
        self.assertEqual((a["tree_cw_rate"], a["tree_wc_rate"]), (.5, 1.))
        self.assertEqual(a["shuffle_consistency"], 1.)
        self.assertEqual(a["shuffle_rank"], 1.)
        self.assertEqual(a["delete_accuracy"], 1.)
        self.assertEqual(a["delete_consistency"], .75)
        self.assertEqual(a["delete_common_consistency"], 1.)
        self.assertEqual(a["delete_rank"], 1.)
        self.assertEqual(a["delete_wc_rate"], 1.)
        self.assertEqual(result, json.loads((self.path / "summary.json").read_bytes()))
        by_seed = json.loads((self.path / "by_seed.json").read_bytes())
        self.assertEqual(by_seed["A"]["41"]["accuracy"], .5)
        self.assertIsNone(by_seed["A"]["42"]["delete_wc_rate"])
        with (self.path / "paired.csv").open(encoding="utf-8") as f:
            pairs = {r["model"]: float(r["delta_pp"]) for r in csv.DictReader(f)}
        self.assertEqual(pairs, {"A": 25., "tree": -25.})
        with (self.path / "strata.csv").open(encoding="utf-8") as f:
            strata = {(r["model"], r["value"]): float(r["accuracy"]) for r in csv.DictReader(f)}
        self.assertEqual(strata["A", "qa"], 1.)
        self.assertEqual(strata["A", "code"], .5)
        with self.assertRaises(FileExistsError):
            self.score()

    def test_tie_choice_follows_presentation_but_ranking_is_id_aligned(self):
        row = self.preds["A"][41][0]
        row["rounds"][-1] = [2, 2, 0]
        row["shuffle"] = dict(order=list("bac"), logits=[2, 2, 0])
        a = self.score()["A"]
        self.assertEqual(a["shuffle_rank"], 1.)
        self.assertEqual(a["shuffle_consistency"], .75)
        self.assertEqual(metrics._rank({"a": 1, "b": 2}, {"b": 2, "a": 2}), .5)
        self.assertEqual(metrics._rank({"a": 1, "b": 2}, {"b": 1, "a": 2}), 0.)
        self.assertIsNone(metrics._rank({"a": 1, "b": 2}, {"b": 1}))

    def test_cannot_delete_any_positive(self):
        self.preds["A"][41][1]["delete"] = dict(order=list("ac"), logits=[2, 0])
        with self.assertRaisesRegex(ValueError, "lost gold"):
            self.score()

    def test_duplicate_trace_rejected(self):
        self.preds["A"][41].append(sample("x", "a", "c"))
        with self.assertRaisesRegex(ValueError, "qids"):
            self.score()

    def test_nonfinite_scores_rejected(self):
        self.preds["A"][41][0]["rounds"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "logits"):
            self.score()

    def test_uneven_cluster_sizes_are_preserved(self):
        values = np.array([[1., 0.], [0., 1.], [0., 1.]])
        draws = metrics._bootstrap(["a", "b", "b"], values)
        self.assertEqual(set(draws[:, 0]), {0, 1/3, 1})
        np.testing.assert_allclose(draws.sum(1), 1.)


if __name__ == "__main__":
    unittest.main()
