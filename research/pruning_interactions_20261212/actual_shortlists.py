"""Post-hoc reconstruction of actual KEV-4B shortlist decisions from archive scores.
Use Python 3.11 + NumPy. No model, fitting or changes to the input archives.
"""
from collections import Counter
from statistics import mean

import replay as rp

FILES = {
    "dependency": rp.DEP / "final-out",
    "hybrid": rp.HYB / "hybrid/kev4",
    "masprism_top3": rp.EXT / "masprism/kev4",
    "triage": rp.EXT / "triage/kev4",
}
METHODS = ("old", "first", "stronger", "mean_single", "additive")


def predict(kept, original, singles):
    """The target scores, answer key and model's double-deletion choice are unavailable here."""
    def impact(v):
        changes = [v[i]-original[i] for i in kept]
        return max(changes)-min(changes)
    assert len(singles) >= 2
    return {
        "old": original,
        "first": singles[0],
        "stronger": max(singles, key=impact),
        "mean_single": {i: mean(z[i] for z in singles) for i in kept},
        "additive": {i: original[i]+sum(z[i]-original[i] for z in singles) for i in kept},
    }


def all_non_gold_checks(data, archive):
    """Restrict to initially correct traces. For each, try every archived non-gold single
    and only the prechosen double omissions, in chronological order. Count each trace once."""
    questions = rp.who(rp.SCALE / "questions.jsonl")
    records = []
    for q, case in data.items():
        s, g = case["ids"], case["gold"]
        if rp.winner(archive[q, s], s) != g:
            continue
        def select(t):
            return rp.winner(archive[q, t], t)
        singles = {i:select(tuple(j for j in s if j != i)) for i in s if i != g}
        orders = [tuple(v["order"]) for v in questions[q]["views"] if v["arm"] == "double" and g in v["order"]]
        assert all(len(t) == len(s)-2 and t == tuple(j for j in s if j in t) for t in orders)
        assert len(set(orders)) == len(orders)
        doubles = [select(t) for t in orders]
        targets = {k:c for k,(t,a,b,c) in case["arms"].items() if g in t and 2 <= len(t) < len(s)}
        losses = [k for k, c in targets.items() if c != g]
        records.append(dict(qid=q, group=case["group"], gold=g, n=len(s),
                    single_n=len(singles), single_losses=sum(x != g for x in singles.values()),
                    tested_double_n=len(doubles), tested_double_losses=sum(x != g for x in doubles),
                    real_selectors=len(targets), real_losses=len(losses), loss_sources=" ".join(losses),
                    singles=" ".join(i+"->"+c for i,c in singles.items()),
                    tested_doubles=" ".join("+".join(i for i in s if i not in t)+"->"+v
                                          for t,v in zip(orders,doubles,strict=True)),
                    **{k:targets.get(k, "") for k in FILES}))
    assert len(records) == 26 and sum(r["single_n"] for r in records) == 206
    assert sum(r["single_losses"] for r in records) == 34
    rp.table("actual_initially_correct.csv", records)
    stable = [r for r in records if not r["single_losses"]]
    return dict(initially_correct=len(records), all_singles_right=len(stable),
                tested_doubles_wrong=sum(r["tested_double_losses"] for r in stable),
                real_filter_eligible=sum(bool(r["real_selectors"]) for r in stable),
                stable_any_real_loss=[r["qid"] for r in stable if r["real_losses"]])


def read_cases():
    data = rp.load()
    archive = rp.scores(rp.SCALE / "kev4/predictions.jsonl")
    rows, checks, seen = [], {}, {}
    for arm, path in FILES.items():
        actual = rp.scores(path / "predictions.jsonl")
        common = actual.keys() & archive.keys()
        assert all(actual[k] == archive[k] for k in common)
        omitted = Counter()
        for q, case in data.items():
            kept, a, b, c = case["arms"][arm]
            s, g = case["ids"], case["gold"]
            z = archive[q, s]
            assert actual[q, s] == z and rp.winner(z, s) == a and rp.winner(z, kept) == b
            remove = [i for i in s if i not in kept]
            if len(kept) < 2:
                assert b == c
                omitted["single_left"] += 1
                continue
            target = actual[q, kept]
            assert rp.winner(target, kept) == c
            if len(remove) < 2:
                omitted["nothing_removed" if not remove else "one_removed"] += 1
                assert b == c
                continue
            parents = [archive[q, tuple(i for i in s if j != i)] for j in remove]
            singles = [rp.winner(p, tuple(p)) for p in parents]
            scores = predict(kept, z, parents)
            pred = {method: rp.winner(v, kept) for method, v in scores.items()}
            assert pred["old"] == b
            if (q, kept) in seen:
                assert seen[q, kept] == (target, pred, g, a, b, c)
            seen[q, kept] = target, pred, g, a, b, c
            # Winner pair chosen for descriptive inspection only, after predictions are made.
            gap = lambda v: (v[b]-v[c] if b != c else None)
            rows.append(dict(arm=arm, qid=q, group=case["group"], gold=g, a=a, b=b, c=c,
                             removed=" ".join(remove), kept=" ".join(kept), n_delete=len(remove),
                             n_keep=len(kept), gold_kept=int(g in kept), a_kept=int(a in kept),
                             single_choices=" ".join(singles),
                             every_single_stable=int(all(i == a for i in singles)),
                             **pred, bc_old_gap=gap(z), bc_pred_gap=gap(scores["additive"]),
                             bc_true_gap=gap(target), bc_single_gaps=" ".join(str(gap(v)) for v in parents)
                             if b != c else ""))
        checks[arm] = dict(full_equal=len(data), matched_keys=len(common),
                           mismatched_keys=0, omitted=dict(omitted))
        assert sum(r["arm"] == arm for r in rows) == len(data)-sum(omitted.values())
    return rows, checks, all_non_gold_checks(data, archive)


def compare(rows, arm, cohort):
    for method in METHODS:
        d = Counter()
        pairs, decision_pairs = [], []
        for r in rows:
            a, b, c, g, p = (r[k] for k in ("a", "b", "c", "gold", method))
            changed, alarm, correct = b != c, p != b, p == c
            gain, loss = b != g == c, b == g != c
            d["switch"] += changed
            d["hits"] += correct
            d["new_choice_hits"] += changed and correct
            d["alarms"] += alarm
            d["false_switch"] += alarm and not changed
            d["alerts_on_switch"] += alarm and changed
            d["bc_gain"] += gain
            d["bc_loss"] += loss
            d["bc_gain_alerts"] += alarm and gain
            d["bc_loss_alerts"] += alarm and loss
            d["abc_original_harms"] += loss and a == g
            d["original_harms_flagged"] += alarm and loss and a == g
            d["b_correct"] += b == g
            d["c_correct"] += c == g
            gated = b if alarm else c
            d["block_correct"] += gated == g
            pairs.append((r["group"], 100*(int(r["additive"] == c)-int(correct))))
            decision_pairs.append((r["group"], 100*(int(gated == g)-int(c == g))))
        assert d["hits"] == len(rows)-d["switch"]-d["false_switch"]+d["new_choice_hits"]
        assert d["block_correct"] == d["c_correct"]+d["bc_loss_alerts"]-d["bc_gain_alerts"]
        delta, lo, hi = rp.interval(pairs)
        diff, dl, dh = rp.interval(decision_pairs)
        yield dict(arm=arm, cohort=cohort, method=method, menus=len(rows),
                   traces=len({r["qid"] for r in rows}), groups=len({r["group"] for r in rows}),
                   **d, additive_minus_method_pp=delta, low=lo, high=hi,
                   block_minus_c_pp=diff, block_low=dl, block_high=dh)


def single_check(sub, arm):
    for stable in (1, 0):
        rows = [r for r in sub if r["a_kept"] and r["every_single_stable"] == stable]
        assert all(r["b"] == r["a"] for r in rows)
        correct = [r for r in rows if r["a"] == r["gold"]]
        wrong = [r for r in rows if r["a"] != r["gold"]]
        harms = [r for r in correct if r["c"] != r["a"]]
        gains = [r for r in wrong if r["c"] == r["gold"]]
        changes = [r for r in rows if r["c"] != r["a"]]
        yield dict(arm=arm, every_single_stable=stable, menus=len(rows),
                   traces=len({r["qid"] for r in rows}), groups=len({r["group"] for r in rows}),
                   initially_correct=len(correct), initially_wrong=len(wrong), switched=len(changes),
                   correct_to_wrong=len(harms), wrong_to_correct=len(gains),
                   wrong_to_other_wrong=len(changes)-len(harms)-len(gains),
                   n_correct_traces=len({r["qid"] for r in correct}),
                   n_harmed_traces=len({r["qid"] for r in harms}),
                   harms=" ".join(r["qid"] for r in harms), gains=" ".join(r["qid"] for r in gains))


def main():
    rows, checks, protected = read_cases()
    # Same original step IDs, same trace AND identical scores required before pooling.
    distinct = list({(r["qid"],r["kept"]):r for r in rows}.values())
    summary, stability = [], []
    for arm in (*rp.ARMS, "distinct"):
        sub = distinct if arm == "distinct" else [r for r in rows if r["arm"] == arm]
        stability.extend(single_check(sub, arm))
        for cohort, subset in [
            ("real", sub),
            ("gold_kept", [r for r in sub if r["gold_kept"]]),
            ("three_or_more", [r for r in sub if r["n_delete"] >= 3]),
        ]:
            summary += list(compare(subset, arm, cohort))
    rp.table("actual_cases.csv", rows)
    rp.table("actual_stability.csv", stability)
    rp.table("actual_contrasts.csv", summary)
    rp.dump("actual_audit.json", dict(sources=rp.HASHES, checks=checks, protected=protected, unique_pairs=len(distinct),
            unique_questions=len({r["qid"] for r in distinct}), seed=rp.SEED, reps=rp.R,
            scope="Frozen actual shortlists. Predict native C from old KEV-4B and single omissions. "
                  "At least two steps removed and two remaining. Per unique menu, resample task groups."))
    for r in summary:
        if r["cohort"] == "real" and r["method"] == "additive":
            print(r)


if __name__ == "__main__":
    main()
