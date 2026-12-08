"""Analyze frozen choice-response bundles. Run with --help for the CLI.

Stable candidate identities only align rows and break exact ties. Labels are
joined for fitting/validation/evaluation after gold-blind feature extraction.
"""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


SIMPLE = ["single", "perm_mean", "perm_vote", "mask_mean", "delete_mean", "combined", "full_only"]
REAL = ["delete_mean", "combined", "B3", "B4"]
BLOCKS = {
    "B0": ["base"], "B1": ["base", "perm"], "B2": ["base", "perm", "M"],
    "B3": ["base", "perm", "D"], "B4": ["base", "perm", "D", "M", "resid"],
}
COST_FIELDS = ("queries", "forwards", "tokens", "processed_tokens", "seconds")


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(s) for s in f if s.strip()]


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def write_json(path, obj):
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def write_line(f, obj):
    f.write(json.dumps(clean(obj), ensure_ascii=False, separators=(",", ":")) + "\n")


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(clean(rows))


def winner(scores, ids):
    maximum = max(scores)
    return min(c for c, v in zip(ids, scores) if v == maximum)


def aligned(menu, ids):
    order, score = menu["order"], np.asarray(menu["logits"], dtype=float)
    if len(set(order)) != len(order) or len(order) != len(score) or not np.isfinite(score).all():
        raise ValueError("invalid candidate identities or non-finite/missing logits")
    index = np.array([ids.index(c) for c in order])
    lp = np.full(len(ids), np.nan)
    lp[index] = score - logsumexp(score)
    slots = np.full(len(ids), np.nan)
    slots[index] = np.linspace(0., 1., len(order))
    return lp, slots


def stats_row(logp, ids):
    """Per-candidate probability, log margin vs best opponent, winner."""
    present = np.flatnonzero(np.isfinite(logp))
    if len(present) < 2:
        raise ValueError("probe has fewer than two options")
    second, first = np.partition(logp[present], -2)[-2:]
    margin = logp - np.where(logp == first, second, first)
    wins = np.full(len(ids), np.nan)
    wins[present] = 0
    tied = [i for i in present if logp[i] == first]
    wins[min(tied, key=ids.__getitem__)] = 1
    return np.exp(logp), margin, wins


def stat(values, op):
    return op(values) if len(values) else np.nan


def menu_features(rows, ids):
    """Summarize candidates within a fixed menu size. Never count absence as loss."""
    features = {k: [] for k in ("p", "sd_p", "margin", "sd_margin", "low_margin", "win", "position_slope", "count")}
    stats = [(stats_row(lp, ids), pos) for lp, pos in rows]
    for i in range(len(ids)):
        obs = [(p[i], m[i], w[i], pos[i]) for (p, m, w), pos in stats if np.isfinite(p[i])]
        vals = np.asarray(obs).reshape(-1, 4)
        probs, margins, wins, pos = vals.T
        slope = (np.mean((pos - pos.mean()) * (probs - probs.mean())) / np.var(pos)
                 if len(pos) >= 2 and np.var(pos) > 1.e-12 else np.nan)
        for key, value in zip(features, (stat(probs, np.mean), stat(probs, np.std),
                stat(margins, np.mean), stat(margins, np.std), stat(margins, np.min),
                stat(wins, np.mean), slope, len(obs))):
            features[key].append(value)
    return {k: np.array(v, dtype=float) for k, v in features.items()}


def finite_mean(arrays):
    ar = np.asarray(arrays)
    counts = np.isfinite(ar).sum(axis=0)
    return np.divide(np.nansum(ar, axis=0), counts, out=np.full(ar.shape[1:], np.nan), where=counts > 0)


def across_sizes(groups, ids):
    summaries = [menu_features(rows, ids) for rows in groups.values()]
    if not summaries:
        return menu_features([], ids)
    return {k: finite_mean([v[k] for v in summaries]) for k in summaries[0]}


def residual_features(residuals, ids):
    keys = ("mean", "sd", "min", "mean_abs_pair_shift", "count")
    sizes = []
    for rows in residuals.values():
        features = {k: [] for k in keys}
        ar = np.array(rows)
        for i in range(len(ids)):
            vals = ar[np.isfinite(ar[:, i])]
            diffs = np.delete(vals - vals[:, [i]], i, axis=1)
            for key, value in zip(keys, (stat(vals[:, i], np.mean), stat(vals[:, i], np.std),
                    stat(vals[:, i], np.min), stat(np.abs(diffs[np.isfinite(diffs)]), np.mean), len(vals))):
                features[key].append(value)
        sizes.append(features)
    return {k: finite_mean([s[k] for s in sizes]) if sizes else np.full(len(ids), 0. if k == "count" else np.nan) for k in keys}


def cost(b, f_idx=(), d_idx=()):
    """Logical cost of unique required menus. Measured replay noise is excluded."""
    # The tree runner materializes its shared state/option encodings in the
    # first complete-pool call. All tree methods here require that setup.
    if b["model"] == "tree":
        f_idx = sorted({0, *f_idx})
    jobs = {}
    for typ, indices in (("full", f_idx), ("deleted", d_idx)):
        for i in indices:
            m = b[typ][i]
            jobs.setdefault(tuple(m["order"]), m)
    result = {"queries": len(jobs)}
    for key in COST_FIELDS[1:]:
        # Missing instrumentation stays missing. 'queries' is always available.
        values = [m.get(key) for m in jobs.values()]
        result[key] = sum(values) if all(v is not None for v in values) else None
    return result


def features(b, base_full):
    ids = b["pool"]
    if len(ids) != len(set(ids)) or len(ids) < 2 or not all(isinstance(x, str) for x in ids):
        raise ValueError(f"invalid pool: {ids}")
    full = b["full"]
    if any(set(f["order"]) != set(ids) for f in full) or full[0]["order"] != ids:
        raise ValueError("full menu or original order inconsistent with pool")
    deleted = b["deleted"]
    nf = int(b.get("base_full", base_full or max([d["parent"] + 1 for d in deleted] + [len(full) if not deleted else 1])))
    if not 1 <= nf <= len(full):
        raise ValueError("base_full outside available full menus")
    full_rows = [aligned(m, ids) for m in full]
    lp0, _ = full_rows[0]
    p, margin, _ = stats_row(lp0, ids)
    tie_rank = np.array([1 + np.sum(lp0 > v) for v in lp0])
    blocks = {"base": {"p": p, "logp": lp0, "rank": tie_rank, "margin": margin}}
    # A shared linear scorer cannot use standalone question constants. Include
    # interactions so dependence on question-level concentration is estimable.
    entropy = -sum(p * lp0)
    topp = np.sort(lp0)
    gap = topp[-1] - topp[-2]
    for name, val in (("entropy", entropy), ("gap", gap), ("sd_logp", np.std(lp0))):
        blocks["base"][name] = np.full(len(ids), val)
        blocks["base"]["logp_x_" + name] = lp0 * val
    blocks["perm"] = menu_features(full_rows[:nf], ids)
    masks, real, residuals = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in deleted:
        k, pi = len(d["order"]), d["parent"]
        if not 0 <= pi < nf or k >= len(ids):
            raise ValueError("invalid matched deletion parent or size")
        target = set(d["order"])
        if [c for c in full[pi]["order"] if c in target] != d["order"]:
            raise ValueError("deleted menu does not preserve parent order")
        lp, pos = aligned(d, ids)
        valid = np.isfinite(lp)
        lm = np.full(len(ids), np.nan)
        parent_lp = full_rows[pi][0][valid]
        lm[valid] = parent_lp - logsumexp(parent_lp)
        masks[k].append((lm, pos))
        real[k].append((lp, pos))
        residuals[k].append(lp - lm)
    blocks["M"], blocks["D"] = across_sizes(masks, ids), across_sizes(real, ids)
    blocks["resid"] = residual_features(residuals, ids)
    missing = ~np.isfinite(blocks["D"]["p"])
    dm = np.where(missing, p, blocks["D"]["p"])
    mm = np.where(missing, p, blocks["M"]["p"])
    nd = len(deleted)
    nf_equal = min(len(full), nf + nd)
    simple = {"single": p, "perm_mean": blocks["perm"]["p"], "perm_vote": blocks["perm"]["win"],
              "mask_mean": mm, "delete_mean": dm, "combined": (dm + blocks["perm"]["p"])/2,
              "full_only": np.mean([np.exp(lp) for lp, _ in full_rows[:nf_equal]], axis=0)}
    parents = set(d["parent"] for d in deleted)
    extra = {0} if missing.any() else set()
    basic, perm = cost(b, [0]), cost(b, range(nf))
    mask_cost, delete_cost = cost(b, parents | extra), cost(b, extra, range(nd))
    mixed = cost(b, range(nf), range(nd))
    costs = {"single": basic, "B0": basic, "perm_mean": perm, "perm_vote": perm, "B1": perm,
             "mask_mean": mask_cost, "B2": perm, "delete_mean": delete_cost, "combined": mixed,
             "B3": mixed, "B4": mixed, "full_only": cost(b, range(nf_equal))}
    # When the selected response needs D only, it may cost fewer queries
    # than F+D. Match each possible selected method's actual query count.
    for m in REAL:
        prefix = costs[m]["queries"]
        if prefix > len(full):
            raise ValueError(f"insufficient full permutations to match {m} query budget")
        name = "perm_at_" + m
        simple[name] = np.mean([np.exp(lp) for lp, _ in full_rows[:prefix]], axis=0)
        costs[name] = cost(b, range(prefix))
        if costs[name]["queries"] != prefix:
            raise ValueError("duplicate full permutation in a matched-budget prefix")
    # Nested prefixes are reported as exploratory permutation budgets.
    for prefix in sorted({1, max(1, nf // 2), nf, nf_equal}):
        name = "perm_prefix_" + str(prefix)
        simple[name] = np.mean([np.exp(lp) for lp, _ in full_rows[:prefix]], axis=0)
        costs[name] = cost(b, range(prefix))
    if nd >= 2:
        # Nested, label-blind prefixes of the frozen list; sparse exposures
        # use the same per-candidate original-probability fallback as the full policy.
        count = max(1, nd // 2)
        group = defaultdict(list)
        for d in deleted[:count]:
            group[len(d["order"])].append(aligned(d, ids))
        short = across_sizes(group, ids)["p"]
        needs_base = not np.isfinite(short).all()
        short = np.where(np.isfinite(short), short, p)
        simple["delete_half"] = short
        simple["combined_half"] = (short + blocks["perm"]["p"]) / 2
        costs["delete_half"] = cost(b, [0] if needs_base else [], range(count))
        costs["combined_half"] = cost(b, range(nf), range(count))
    diag = []
    for k, rows in real.items():
        present = np.asarray([np.isfinite(lp) for lp, _ in rows], dtype=int)
        exposure = present.sum(axis=0)
        pairs = (present.T @ present)[np.triu_indices(len(ids), k=1)]
        positions = np.array([[sum(d["order"][slot] == i for d in deleted if len(d["order"]) == k)
                               for slot in range(k)] for i in ids])
        ar = np.array(residuals[k])
        diag.append({"k": k, "probe_count": len(rows), "exposure_min": exposure.min(),
                     "exposure_max": exposure.max(), "pair_min": pairs.min(), "pair_max": pairs.max(),
                     "position_min": positions.min(), "position_max": positions.max(),
                     "mean_abs_log_residual": np.nanmean(abs(ar)), "max_abs_log_residual": np.nanmax(abs(ar)),
                     "residual_observations": np.isfinite(ar).sum()})
    out = {k: b[k] for k in ("dataset", "model", "qid", "group", "split", "condition", "pool")}
    out.update(blocks=blocks, simple=simple, costs=costs, nd=nd, nf=nf, nf_equal=nf_equal, diagnostics=diag,
               missing=missing.tolist(), base_margin=float(gap), input_tokens=full[0].get("tokens"),
               equal_budget=(mixed["queries"] == costs["full_only"]["queries"]))
    return out


def matrix(row, method):
    return np.column_stack([v for group in BLOCKS[method] for v in row["blocks"][group].values()])


def transform(X, center, scale):
    missing = ~np.isfinite(X)
    return np.column_stack([(np.where(missing, center, X) - center) / scale, missing.astype(float)])


def fit(rows, method, gold, l2):
    started = time.perf_counter()
    xs = [matrix(r, method) for r in rows]
    raw = np.vstack(xs)
    # Each question has the same total weight in normalization and in the loss.
    weights = np.concatenate([np.full(len(x), 1/len(x)) for x in xs])[:, None]
    valid = np.isfinite(raw)
    count = (valid * weights).sum(axis=0)
    means = np.nansum(raw * weights, axis=0) / np.maximum(count, 1.e-15)
    variance = np.nansum((raw-means)**2 * weights, axis=0) / np.maximum(count, 1.e-15)
    scale = np.sqrt(variance)
    scale[scale < 1.e-8] = 1.
    X = transform(raw, means, scale)
    lens = np.array([len(x) for x in xs])
    offsets = np.r_[0, np.cumsum(lens)[:-1]]
    correct = np.concatenate([[c in gold[(r["dataset"], r["qid"])] for c in r["pool"]] for r in rows])
    if not np.all(np.add.reduceat(correct.astype(int), offsets)):
        raise ValueError("training pool missing all gold candidates")

    def objective(w):
        y = X @ w
        def grouped_softmax(scores):
            high = np.maximum.reduceat(scores, offsets)
            ex = np.exp(scores - np.repeat(high, lens))
            sums = np.add.reduceat(ex, offsets)
            return high + np.log(sums), ex / np.repeat(sums, lens)
        log_all, p_all = grouped_softmax(y)
        log_gold, p_gold = grouped_softmax(np.where(correct, y, -np.inf))
        return ((log_all - log_gold).mean() + l2 * w.dot(w)/2,
                X.T @ (p_all-p_gold)/len(rows) + l2*w)
    fitted = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol": 1.e-11})
    if not fitted.success:
        raise RuntimeError(f"{method} optimizer failed: {fitted.message}")
    names = [g + "." + k for g in BLOCKS[method] for k in rows[0]["blocks"][g]]
    return clean({"names": names, "weights": fitted.x, "mean": means, "scale": scale,
                  "l2": l2, "iterations": fitted.nit, "seconds": time.perf_counter()-started})


def score(row, method, models):
    if method not in BLOCKS:
        return row["simple"][method]
    m = models[method]
    return transform(matrix(row, method), np.array(m["mean"]), np.array(m["scale"])) @ np.array(m["weights"])


def rate(a, n):
    return a / n if n else None


def transition(records):
    # Records are (qid, source_group, from_id, to_id, gold_set).
    n = len(records)
    cc = cw = wc = ww = w_change = 0
    for _, _, old, new, labels in records:
        a, b = old in labels, new in labels
        cc += int(a and b)
        cw += int(a and not b)
        wc += int(not a and b)
        ww += int(not a and not b)
        w_change += int(not a and not b and old != new)
    changed = sum(old != new for _, _, old, new, _ in records)
    correct_groups = [g for _, g, old, _, y in records if old in y]
    upper = (1 - .05**(1/len(correct_groups)) if cw == 0 and correct_groups and
             len(set(correct_groups)) == len(correct_groups) else None)
    return {"n": n, "correct_before": cc+cw, "correct_after": cc+wc,
            "accuracy_before": rate(cc+cw, n), "accuracy": rate(cc+wc, n),
            "rescue": wc, "harm": cw, "rescue_rate": rate(wc, wc+ww), "harm_rate": rate(cw, cw+cc),
            "net_gain": rate(wc-cw, n), "changed": changed, "consistent_rate": rate(n-changed, n),
            "correct_to_correct": cc, "wrong_to_wrong": ww, "wrong_to_another_wrong": w_change,
            "zero_harm_upper_95_if_independent": upper}


def interval(records, seed, samples):
    groups = defaultdict(list)
    for _, g, old, new, labels in records:
        groups[g].append(int(new in labels) - int(old in labels))
    cells = list(groups.values())
    if len(cells) < 2:
        return {"clusters": len(cells), "gain_ci_lo": None, "gain_ci_hi": None}
    rng = np.random.default_rng(seed)
    sums = np.array([sum(c) for c in cells])
    sizes = np.array([len(c) for c in cells])
    draws = []
    for chunk in range(0, samples, 200):
        idx = rng.integers(len(cells), size=(min(200, samples-chunk), len(cells)))
        draws.extend(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1))
    lo, hi = np.quantile(draws, [.025, .975])
    return {"clusters": len(cells), "gain_ci_lo": lo, "gain_ci_hi": hi}


def id_keys(r):
    return {k: r[k] for k in ("dataset", "model", "qid", "group", "split", "condition")}


def agent_result(label, choice):
    if "gold_agents" not in label or "candidate_agents" not in label:
        return None
    normalize = lambda s: str(s).strip().casefold()
    prediction = label["candidate_agents"][choice]
    return normalize(prediction) in {normalize(x) for x in label["gold_agents"]}


def average_cost(items):
    out = {}
    for k in COST_FIELDS:
        vals = [x[k] for x in items]
        out["avg_"+k] = np.mean(vals) if all(v is not None for v in vals) else None
        out["total_"+k] = sum(vals) if all(v is not None for v in vals) else None
    return out


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def analyze(args):
    if args.l2 <= 0 or args.bootstrap < 1:
        raise ValueError("l2 and bootstrap count must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = {}
    label_metadata = {}
    for row in lines(args.labels):
        key = (row["dataset"], row["qid"])
        y = row["gold"]
        labels = set(y if isinstance(y, list) else [y])
        if key in gold and gold[key] != labels:
            raise ValueError(f"conflicting labels for {key}")
        gold[key] = labels
        label_metadata[key] = row
    runs = defaultdict(list)
    seen = set()
    group_splits = {}
    question_groups = {}
    diagnostics = []
    with (out/"features.jsonl").open("w", encoding="utf-8") as ff:
        for b in lines(args.responses):
            r = features(b, args.base_full)
            key = (r["dataset"], r["model"], r["qid"], r["condition"])
            if key in seen:
                raise ValueError(f"duplicate pool {key}")
            seen.add(key)
            group_key = (r["dataset"], r["group"])
            if group_splits.setdefault(group_key, r["split"]) != r["split"]:
                raise ValueError(f"source group crosses splits {group_key}")
            qkey = (r["dataset"], r["qid"])
            if question_groups.setdefault(qkey, group_key) != group_key:
                raise ValueError(f"question has inconsistent source groups {qkey}")
            runs[key[:2]].append(r)
            diag_key = id_keys(r)
            diagnostics.extend([{**diag_key, **d} for d in r["diagnostics"]])
            write_line(ff, {**diag_key, "pool": r["pool"], "features": r["blocks"], "version": 1})
    table(out/"diagnostics.csv", diagnostics)
    frozen = {"format": 1, "inputs_sha256": {"responses": digest(args.responses), "labels": digest(args.labels)},
              "l2": args.l2, "selection": "validation full-pool accuracy; tie: fewer mean queries, then predefined order",
              "bootstrap_seed": args.seed, "bootstrap_draws": args.bootstrap,
              "bootstrap_unit": "source group within dataset", "candidate_tie": "lexicographic stable identity",
              "missing_submenu": "fallback to original probability per unobserved candidate; training-mean imputation plus indicator for learned features",
              "fixed_k": "summarize each observed k separately and give each k equal weight",
              "runs": []}
    prior = None
    if args.apply_frozen:
        prior = json.loads(Path(args.apply_frozen).read_text(encoding="utf-8-sig"))
        if prior["format"] != frozen["format"]:
            raise ValueError("unsupported frozen format")
        frozen["applied_freeze_sha256"] = digest(args.apply_frozen)
    by_run = {}
    for (ds, model), rows in runs.items():
        tr = [r for r in rows if r["split"] == "train" and r["condition"] == "full"]
        va = [r for r in rows if r["split"] == "validation" and r["condition"] == "full"]
        if prior is not None:
            existing = next((p for p in prior["runs"] if (p["dataset"], p["model"]) == (ds, model)), None)
            if existing is None:
                raise ValueError(f"no validation freeze for {(ds, model)}")
            blocked_groups = set(existing["train_validation_groups"])
            if any(r["split"]=="test" and r["group"] in blocked_groups for r in rows):
                raise ValueError("test overlaps frozen fitting/selection source groups")
            by_run[(ds,model)] = (existing["models"], {k:existing[k] for k in ("selected_simple","selected_real")})
            frozen["runs"].append(existing)
            continue
        fits = {m: fit(tr, m, gold, args.l2) for m in BLOCKS} if tr else {}
        methods = SIMPLE + list(fits)
        vscores = {}
        for m in methods:
            pred = [winner(score(r, m, fits), r["pool"]) for r in va]
            vscores[m] = {"correct": sum(c in gold[(ds, r["qid"])] for c, r in zip(pred, va)),
                          "n": len(va), "avg_queries": rate(sum(r["costs"][m]["queries"] for r in va), len(va))}
        def select(options):
            return min((m for m in options if m in methods),
                       key=lambda m: (-vscores[m]["correct"], vscores[m]["avg_queries"], options.index(m))) if va else None
        selected = {"selected_simple": select(SIMPLE), "selected_real": select(REAL)}
        by_run[(ds, model)] = (fits, selected)
        frozen["runs"].append({"dataset": ds, "model": model, "train_n": len(tr), "validation_n": len(va),
                               "train_validation_groups": sorted({r["group"] for r in [*tr,*va]}),
                               "validation_scores": vscores, "models": fits, **selected})
    # Persist fitted transforms, coefficients and method choices before test scoring.
    freeze_name = "evaluation.json" if prior is not None else "frozen.json"
    write_json(out/freeze_name, frozen)
    main, external, budgets, comparisons, strata, analyses = [], [], [], [], [], []
    examples, signals, official = [], [], []
    with (out/"predictions.jsonl").open("w", encoding="utf-8") as pf:
        for (ds, model), rows in runs.items():
            fits, selected = by_run[(ds, model)]
            aliases = {k: v for k, v in selected.items() if v is not None}
            if "selected_real" in aliases:
                aliases["perm_equal_selected_real"] = "perm_at_" + aliases["selected_real"]
            common = {"dataset": ds, "model": model}
            test = [r for r in rows if r["split"] == "test"]
            complete = {r["qid"]: r for r in test if r["condition"] == "full"}
            if not complete:
                continue
            ids = list(complete)
            qs = [complete[q] for q in ids]
            methods = SIMPLE + list(fits) + list(aliases)
            preds = {}
            for r in test:
                if not set(r["pool"]) & gold[(ds, r["qid"])]:
                    raise ValueError(f"evaluation pool dropped gold {id_keys(r)}")
                row_pred = {}
                for method in list(r["simple"]) + list(fits) + list(aliases):
                    m = aliases.get(method, method)
                    scores = score(r, m, fits)
                    w = winner(scores, r["pool"])
                    row_pred[method] = w
                    row_label = label_metadata[(ds, r["qid"])]
                    agent_correct = agent_result(row_label, w)
                    fallback = m in ("mask_mean", "delete_mean", "combined", "B2", "B3", "B4") and any(r["missing"])
                    write_line(pf, {**id_keys(r), "pool": r["pool"], "gold": sorted(gold[(ds, r["qid"])]),
                               "method": method, "underlying": m, "scores": scores, "prediction": w,
                               "agent_prediction": row_label.get("candidate_agents", {}).get(w),
                               "agent_correct": agent_correct,
                               "joint_correct": (agent_correct and w in gold[ds,r["qid"]]) if agent_correct is not None else None,
                               "no_submenu_observation": fallback, "probability_fallback": fallback and m not in BLOCKS,
                               "cost": r["costs"][m]})
                preds[(r["qid"], r["condition"])] = row_pred
            def records(items, old_m, new_m):
                result = []
                for r in items:
                    q = r["qid"]
                    if q not in complete:
                        raise ValueError(f"missing full test pool {q}")
                    if not set(r["pool"]).issubset(complete[q]["pool"]):
                        raise ValueError(f"external pool introduced candidates for {q}")
                    result.append((q, r["group"], preds[q, "full"][old_m], preds[q, r["condition"]][new_m], gold[ds,q]))
                return result
            for m in methods:
                resolved = aliases.get(m, m)
                rec = records(qs, "single", m)
                values = {**common, "method": m, "underlying": resolved, **transition(rec),
                          **interval(rec, args.seed, args.bootstrap),
                          **average_cost([r["costs"][resolved] for r in qs]),
                          "input_fallback_questions": sum(any(r["missing"]) and resolved in
                          ("mask_mean","delete_mean","combined") for r in qs)}
                if m == "full_only":
                    values["n_equal_query_budget_to_mixed"] = sum(r["equal_budget"] for r in qs)
                main.append(values)
                if m in BLOCKS or m == "selected_simple":
                    analyses.append(values)
                budgets.append({**values, "family": "full_pool_method"})
            for m in sorted(set().union(*(r["simple"] for r in qs))):
                if m.startswith("perm_prefix_") or m.endswith("_half"):
                    valid = [r for r in qs if m in r["simple"]]
                    budgets.append({**common, "method": m, "family": "permutation_prefix" if m.startswith("perm") else "submenu_prefix",
                                    **transition(records(valid,"single",m)), **average_cost([r["costs"][m] for r in valid])})
            for ref in ("single", "B2", "full_only", "perm_equal_selected_real", "selected_simple", "B1", "mask_mean"):
                if "selected_real" in aliases and ref in methods:
                    rec = records(qs, ref, "selected_real")
                    comparisons.append({**common, "from": ref, "to": "selected_real", **transition(rec),
                                        **interval(rec, args.seed, args.bootstrap)})
            # Direct matched feature and aggregation contrasts count even when validation favors B0/B1.
            for ref, alt in [("mask_mean","delete_mean"),("B2","B3"),("B2","B4"),("B3","B4")]:
                if ref in methods and alt in methods:
                    rec = records(qs,ref,alt)
                    comparisons.append({**common,"from":ref,"to":alt,**transition(rec),**interval(rec,args.seed,args.bootstrap)})
            for cond in sorted({r["condition"] for r in test}):
                subset = [r for r in test if r["condition"] == cond]
                if not all("candidate_agents" in label_metadata[(ds, r["qid"])] for r in subset):
                    continue
                for m in methods:
                    step = agent = joint = 0
                    for r in subset:
                        key = (ds, r["qid"])
                        pred = preds[r["qid"],cond][m]
                        agent_ok = agent_result(label_metadata[key], pred)
                        step_ok = pred in gold[key]
                        step += int(step_ok)
                        agent += int(agent_ok)
                        joint += int(agent_ok and step_ok)
                    official.append({**common, "method":m, "condition":cond, "n":len(subset),
                                     "step_correct":step, "agent_correct":agent, "joint_correct":joint,
                                     "step_accuracy":step/len(subset), "agent_accuracy":agent/len(subset),
                                     "joint_accuracy":joint/len(subset)})
            for r in qs:
                for m in aliases:
                    old, new = preds[r["qid"],"full"]["single"], preds[r["qid"],"full"][m]
                    y = gold[ds,r["qid"]]
                    category = ("rescue" if new in y else "harm") if (old in y) != (new in y) else ("stable_wrong" if old==new and new not in y else None)
                    if category and sum(e["dataset"]==ds and e["model"]==model and e["method"]==m and e["category"]==category for e in examples)<3:
                        examples.append({**common,"qid":r["qid"],"method":m,"category":category,
                                         "from":old,"to":new,"gold":"|".join(sorted(y))})
            # Rank-controlled exploratory diagnostics use training questions only.
            cells = defaultdict(list)
            for r in rows:
                if r["split"] != "train" or r["condition"] != "full":
                    continue
                for i, candidate in enumerate(r["pool"]):
                    key = (int(r["blocks"]["base"]["rank"][i]), candidate in gold[ds,r["qid"]])
                    for group, name in (("perm","sd_p"),("D","win"),("resid","mean"),("resid","mean_abs_pair_shift")):
                        val = r["blocks"][group][name][i]
                        if np.isfinite(val):
                            cells[(*key,group+"."+name)].append(val)
            for (rank, correct, feature), vals in sorted(cells.items()):
                signals.append({**common, "split":"train", "base_rank":rank, "gold":correct, "feature":feature,
                                "n":len(vals), "mean":np.mean(vals), "sd":np.std(vals)})
            for cond in sorted({r["condition"] for r in test} - {"full"}):
                variants = [r for r in test if r["condition"] == cond]
                for m in methods:
                    resolved = aliases.get(m, m)
                    groups = defaultdict(list)
                    for r in variants:
                        q = r["qid"]
                        removed = len(complete[q]["pool"]) - len(r["pool"])
                        kept = preds[q,"full"][m] in r["pool"]
                        groups[("all","all")].append(r)
                        groups[(removed, str(kept))].append(r)
                    for (removed,kept), items in groups.items():
                        rec = records(items,m,m)
                        external.append({**common,"method":m,"underlying":resolved,"condition":cond,
                                         "removed":removed,"prior_retained":kept,**transition(rec),
                                         **interval(rec,args.seed,args.bootstrap),
                                         **average_cost([r["costs"][resolved] for r in items])})
            tr = [r for r in rows if r["split"]=="train" and r["condition"]=="full"]
            for axis in ("menu_size", "original_margin", "original_input_tokens"):
                key = "base_margin" if axis=="original_margin" else "input_tokens"
                available = [r[key] for r in tr if r[key] is not None] if axis!="menu_size" else []
                cut = np.median(available) if available else None
                bins = defaultdict(list)
                for r in qs:
                    bucket = len(r["pool"]) if axis=="menu_size" else ("unknown" if cut is None or r[key] is None else ("low" if r[key]<=cut else "high"))
                    bins[bucket].append(r)
                for value, items in bins.items():
                    for m in ["single","full_only",*aliases]:
                        strata.append({**common,"axis":axis,"bucket":value,"training_median":cut,"method":m,
                                       **transition(records(items,"single",m))})
    for name, rows in (("main",main),("ablations",analyses),("external",external),("budgets",budgets),
                       ("comparisons",comparisons),("strata",strata),("cases",examples),("training_signals",signals),
                       ("official_who",official)):
        table(out/(name+".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True, help="pool response bundles JSONL")
    parser.add_argument("--labels", required=True, help="evaluation labels JSONL")
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-full", type=int, default=None, help="overridden by each bundle's base_full")
    parser.add_argument("--l2", type=float, default=.1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--apply-frozen", help="evaluate a prior training/validation freeze without refitting or reselection")
    analyze(parser.parse_args())
