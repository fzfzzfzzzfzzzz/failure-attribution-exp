"""Score the fixed full-row position diagnostic using the two development panels."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from system_one_partial_prefix_score import OUT, RESULTS, ROOT, csv_bytes, frozen, json_bytes, key, rows, sha


POSITION = OUT / "position"
PROTOCOL = ROOT / "configs/system_one_partial_prefix_position_20261203.json"
SITES = ("pre_options", "pre_decide")
CONTENTS = {"real": ("own", "donor"), "oracle": ("true_late", "wrong_late")}
SEED = 20261203
N_BOOT = 10000


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def stamp(files):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def probabilities(raw, order, gold):
    assert raw["order"] == order and set(raw["logits"]) == set(raw["probabilities"]) == set(order)
    z = np.array([raw["logits"][k] for k in order], dtype=np.float64)
    logp = z - np.logaddexp.reduce(z)
    p = np.array([raw["probabilities"][k] for k in order])
    assert np.isfinite(z).all() and np.allclose(np.exp(logp), p, rtol=1e-5, atol=1e-7)
    pred = order[int(np.argmax(z))]
    assert raw["prediction"] == pred and gold and set(gold) <= set(order)
    gold_logp = float(np.logaddexp.reduce([logp[order.index(k)] for k in gold]))
    return dict(prediction=pred, correct=pred in gold, gold_logp=gold_logp,
                gold_probability=float(np.exp(gold_logp)))


def collect(panel):
    folder = POSITION / panel
    raw_file, complete_file, settings = (folder / n for n in ("predictions.jsonl", "complete.json", "settings.json"))
    complete = json.loads(complete_file.read_bytes())
    assert complete["reader_sha"] == sha(raw_file) and complete["protocol_sha"] == sha(PROTOCOL)
    assert complete["settings_sha"] == sha(settings)
    files = [raw_file, complete_file, settings]
    data = RESULTS / "system_one_d123_20261202"
    if panel == "real":
        public_file = OUT / "blind/strict/panel.jsonl"
        prefixes = OUT / "blind/strict/interventions.jsonl"
        label_file = data / "labels/real_train.jsonl"
        public = {key(r): r for r in rows(public_file)}
        intervention = {key(r): r for r in rows(prefixes) if r["budget"] == 96}
        prior = OUT / "run_blind_strict/predictions.jsonl"
        prior_complete = OUT / "run_blind_strict/complete.json"
        prior_meta = json.loads(prior_complete.read_bytes())
        assert prior_meta["reader_sha"] == sha(prior)
        assert prior_meta["input_hashes"] == complete["inputs"] == dict(panel=sha(public_file), interventions=sha(prefixes))
        cache = {(key(r), r["condition"]): r for r in rows(prior)
                 if r["budget"] == 96 and r["condition"] in ("none", *CONTENTS["real"])}
        assert len(cache) == 3 * 48 and intervention.keys() == public.keys()
        files.extend([prefixes, prior, prior_complete])
    else:
        public_file = data / "oracle_dev/inputs.jsonl"
        label_file = data / "labels/dev.jsonl"
        public = {key(r): r for r in rows(public_file) if r["oracle_arm"] == "none"}
        assert complete["inputs"] == dict(inputs=sha(public_file))
    target_n = 48 if panel == "real" else 64
    assert len(public) == target_n == complete["n"] and all(r["split"] == "dev" for r in public.values())
    labels = {key(r): r["gold"] for r in rows(label_file) if key(r) in public}
    groups = defaultdict(dict)
    for r in rows(raw_file):
        slot = r["site"], r["condition"]
        arms = groups[key(r)]
        assert slot not in arms
        arms[slot] = r
    assert groups.keys() == public.keys() == labels.keys()
    slots = {("native", "none"), *((s, c) for s in SITES for c in CONTENTS[panel])}
    assert complete["rows"] == len(slots) * target_n
    scored = []
    for k in sorted(public):
        arms, question, gold = groups[k], public[k], labels[k]
        order = [c["id"] for c in question["candidates"]]
        assert arms.keys() == slots and len(order) == len(set(order))
        base = arms["native", "none"]
        tokens = base["native_ids"]
        start, ends, decide = (base[f] for f in ("first_option_position", "candidate_positions", "decision_position"))
        assert start < min(ends) <= max(ends) < decide
        assert len({r["native_ids_sha256"] for r in arms.values()}) == 1
        assert len({r["realized_tokens"] for (s, c), r in arms.items() if c != "none"}) == 1
        q = dict(panel=panel, dataset=k[0], qid=k[1], depth=question.get("depth"),
                 stratum=k[0] if panel == "real" else f"depth_{question['depth']}", gold=gold, arms={})
        for (site, condition), r in sorted(arms.items()):
            extra = r["extra_ids"]
            n = len(extra)
            index = start if site == "pre_options" else decide
            assert (not n and r["insertion_position"] is None) if site == "native" else r["insertion_position"] == index
            assert r["native_ids"] == tokens and r["physical_ids"] == tokens[:index] + extra + tokens[index:]
            assert r["input_tokens"] == len(tokens)+n and r["realized_tokens"] == n and r["forwards"] == 1
            assert all(r[f"{f}_sha256"] == ids_sha(r[f]) for f in ("native_ids", "physical_ids", "extra_ids"))
            assert r["candidate_positions"] == [e + n * (site == "pre_options") for e in ends]
            assert r["first_option_position"] == start + n * (site == "pre_options") and r["decision_position"] == decide+n
            if condition != "none":
                assert extra == arms["pre_decide", condition]["extra_ids"]
                if panel == "real":
                    assert extra == intervention[k][condition+"_ids"] and r["donor_qid"] == intervention[k]["donor_qid"]
                else:
                    assert r["depth"] == question["depth"] and n > 0
            arm = probabilities(r, order, gold)
            arm.update(realized_tokens=n, input_tokens=r["input_tokens"], donor_qid=r["donor_qid"],
                       physical_ids_sha256=r["physical_ids_sha256"], extra_ids_sha256=r["extra_ids_sha256"],
                       candidate_keys_sha256=r["candidate_keys_sha256"])
            q["arms"][f"{site}/{condition}"] = arm
            if panel == "real" and site in ("native", "pre_decide"):
                old = cache[k, condition]
                for field in ("order", "native_ids_sha256", "physical_ids_sha256", "extra_ids_sha256",
                              "input_tokens", "realized_tokens", "candidate_positions", "decision_position"):
                    assert r[field] == old[field], (k, site, field)
                cached = probabilities(old, order, gold)
                cached.update(identical_logits=old["logits"] == r["logits"],
                              identical_keys=old["candidate_keys_sha256"] == r["candidate_keys_sha256"],
                              max_logit_difference=max(abs(old["logits"][x]-r["logits"][x]) for x in order))
                q["arms"]["cache/"+condition] = cached
        scored.append(q)
    assert sorted(Counter(q["stratum"] for q in scored).values()) == [target_n//2]*2
    return scored, stamp([public_file, label_file, *files])


def bootstrap_indices(data):
    rng = np.random.default_rng(SEED)
    strata = np.array([q["stratum"] for q in data])
    return np.concatenate([rng.choice(index, size=(N_BOOT, len(index)), replace=True)
                           for s in sorted(set(strata)) for index in [np.flatnonzero(strata == s)]], axis=1)


def effects(data, coefficients, draws):
    """A signed sum within every item, followed by a stratified item bootstrap."""
    out = {}
    for metric, name in (("correct", "accuracy"), ("gold_logp", "gold_logp")):
        v = np.asarray([sum(w*q["arms"][a][metric] for a,w in coefficients) for q in data])
        low, high = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
        out.update({f"{name}_delta":float(v.mean()), f"{name}_lo":float(low), f"{name}_hi":float(high)})
        if metric == "correct":
            out.update(delta_positive=int((v>0).sum()), delta_negative=int((v<0).sum()), delta_zero=int((v==0).sum()))
    return out


def summaries(data, panel, scope):
    n = len(data)
    positive, negative = CONTENTS[panel]
    draws = bootstrap_indices(data)
    native = "native/none"
    out = []
    def pair(name, left, right):
        a = [q["arms"][left] for q in data]
        b = [q["arms"][right] for q in data]
        lc, rc = (np.array([x["correct"] for x in arm]) for arm in (a,b))
        out.append(dict(panel=panel, scope=scope, comparison=name, left=left, right=right, n=n,
                        left_correct=int(lc.sum()), right_correct=int(rc.sum()),
                        left_gold_logp=float(np.mean([x["gold_logp"] for x in a])),
                        right_gold_logp=float(np.mean([x["gold_logp"] for x in b])),
                        flips=sum(x["prediction"] != y["prediction"] for x,y in zip(a,b)),
                        fix=int((lc & ~rc).sum()), fix_denom=int((~rc).sum()),
                        harm=int((~lc & rc).sum()), harm_denom=int(rc.sum()),
                        **effects(data, [(left,1),(right,-1)], draws)))
    for site in SITES:
        p, m = site+"/"+positive, site+"/"+negative
        pair(site+"_content", p, m)
        pair(site+"_positive_vs_native", p, native)
        pair(site+"_negative_vs_native", m, native)
    for c in (positive, negative):
        pair("position_"+c, "pre_options/"+c, "pre_decide/"+c)
    if panel == "real":
        for c in ("none", positive, negative):
            fresh = native if c == "none" else "pre_decide/"+c
            pair("full_vs_cache_"+c, fresh, "cache/"+c)
    template = dict.fromkeys(out[0])
    template.update(panel=panel, scope=scope, comparison="position_by_content", n=n,
                    left="pre_options positive-minus-negative", right="pre_decide positive-minus-negative",
                    **effects(data, [(s+"/"+c, site_sign*content_sign) for s, site_sign in zip(SITES,(1,-1))
                                      for c, content_sign in [(positive,1),(negative,-1)]], draws))
    return [*out, template]


def main():
    all_scores, paired, inputs, cached = [], [], {}, []
    for panel in ("real", "oracle"):
        data, digests = collect(panel)
        inputs.update(digests)
        all_scores.extend(data)
        scopes = [("all", data)] + [(s, [q for q in data if q["stratum"] == s])
                                    for s in sorted({q["stratum"] for q in data})]
        for scope, subset in scopes:
            paired.extend(summaries(subset, panel, scope))
            if panel == "real":
                for c in ("none", *CONTENTS[panel]):
                    old = [q["arms"]["cache/"+c] for q in subset]
                    new = [q["arms"][("native" if c == "none" else "pre_decide")+"/"+c] for q in subset]
                    cached.append(dict(scope=scope, condition=c, n=len(old), same_physical_token_ids=len(old),
                                       same_top1=sum(x["prediction"] == y["prediction"] for x,y in zip(old,new)),
                                       same_logits=sum(x["identical_logits"] for x in old),
                                       same_candidate_keys=sum(x["identical_keys"] for x in old),
                                       max_abs_logit_difference=max(x["max_logit_difference"] for x in old)))
    summary = dict(protocol_sha256=sha(PROTOCOL), input_hashes=inputs, development_only=True,
                   scored_items=len(all_scores), full_sequence_predictions=5*len(all_scores),
                   bootstrap=dict(unit="one question", real_strata="task", oracle_strata="depth", seed=SEED,
                                  draws=N_BOOT, interval="percentile 95%, original stratum sizes",
                                  metric_units="accuracy fraction and natural log probability of the gold candidate set"),
                   fix_harm="Fixes are left-correct/right-wrong over all right-wrong; harms are left-wrong/right-correct over all right-correct. Interaction is a within-question difference of paired content contrasts.",
                   oracle_placement="Historical hints were appended to evidence, before the instruction. pre_options inserts their exact tokenized hint after the instruction at the start of the menu.",
                   full_vs_cached=cached, pooled=[r for r in paired if r["scope"] == "all"])
    dest = POSITION / "analysis"
    dest.mkdir(exist_ok=True)
    frozen(dest/"scored.jsonl", b"".join(json_bytes(q) for q in all_scores))
    frozen(dest/"paired.csv", csv_bytes(paired))
    frozen(dest/"summary.json", (json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
