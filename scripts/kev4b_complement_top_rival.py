"""Post-hoc label-free check of the opposed candidates behind a runner-up's two wins."""
import json
from pathlib import Path

import numpy as np

from kev4b_complement_stability import DEST, bootstrap_weights, json_bytes
from kev4b_signal_design import frozen, read
from kev4b_three_design import sha


def describe(rows):
    metrics = []
    for r in rows:
        pos = r["rank"].index(2)
        a = r["A"][pos] == 2
        b = r["B"][pos] == 2
        top_in_a = r["runner_vs_original_top"]["ring"] == "A"
        facing_top = a if top_in_a else b
        avoiding_top = b if top_in_a else a
        metrics.append((facing_top, avoiding_top, a and not b, a and not b and not top_in_a))
    facing, avoiding, did_not_repeat, then_saw_top = np.asarray(metrics, dtype=int).T
    n = len(rows)
    delta = avoiding - facing
    return {
        "runners": n, "perfect_when_facing_original_top": int(facing.sum()),
        "perfect_when_avoiding_original_top": int(avoiding.sum()),
        "perfect_only_when_facing_top": int(((facing == 1) & (avoiding == 0)).sum()),
        "perfect_only_when_avoiding_top": int(((avoiding == 1) & (facing == 0)).sum()),
        "perfect_both": int((facing * avoiding).sum()),
        "paired_avoid_minus_face_rate": float(delta.mean()),
        "paired_difference_ci95": np.quantile((bootstrap_weights(rows) @ delta)/n, [.025, .975]).tolist(),
        "A_perfect_B_not_perfect": int(did_not_repeat.sum()),
        "among_those_B_faced_original_top": int(then_saw_top.sum()),
    }


def main():
    path = DEST / "blind.jsonl"
    assert sha(path) == json.loads((DEST / "blind_manifest.json").read_bytes())["features_sha256"]
    rows = read(path)
    panels = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        panels[dataset] = {}
        for panel in ("main", "external", "confirm", "reserve"):
            splits = ("confirm", "reserve") if panel == "main" else (panel,)
            qs = [r for r in rows if r["dataset"] == dataset and r["split"] in splits]
            if qs:
                panels[dataset][panel] = describe(qs)
    frozen(DEST / "top_rival_assignment.json", json_bytes({
        "scope": "Post-hoc descriptive mechanism check. No gold key is needed or read.",
        "definition": "Each runner-up faces the original first-ranked candidate in exactly one of its two opponent groups. Count two-order sweeps among the same questions with and without the original first-ranked opponent. The other opponent also differs between the two groups.",
        "blind_sha256": sha(path), "script_sha256": sha(Path(__file__)), "panels": panels,
    }))


if __name__ == "__main__":
    main()
