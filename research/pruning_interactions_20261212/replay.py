"""Secondary analysis of archived scores only. Never imports a model or writes to the input archives.

Run with Python 3.11 and numpy. Outputs go beside this script. All candidate IDs
are original step IDs. Counts use the 134 historical Who&When traces.
"""
from collections import defaultdict, Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "results"
SCALE = RES / "kev_scale_stability_20261203"
TREE = RES / "kev_menu_paired_20261201"
DEP = RES / "kev_pruning_20261210"
EXT = RES / "external_pruning_20261211"
HYB = RES / "hybrid_pruning_20261211"
ARMS = ("dependency", "hybrid", "masprism_top3", "triage")
SEED = 20261212
R = 10000
HASHES = {}


def read(file):
    data = file.read_bytes()
    HASHES[file.relative_to(RES).as_posix()] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def records(file):
    return [json.loads(x) for x in read(file).splitlines()]


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")


def table(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def who(file, key="qid"):
    return {r[key]: r for r in records(file) if r["dataset"] == "Who&When"}


def scores(file):
    rows = records(file)
    seal = json.loads(read(file.parent / "complete.json"))
    assert seal["predictions_sha256"] == HASHES[file.relative_to(RES).as_posix()]
    cache = {}
    for r in rows:
        if r["dataset"] != "Who&When":
            continue
        key = r["qid"], tuple(r["order"])
        vals = dict(zip(r["order"], r["logits"], strict=True))
        assert key not in cache and max(vals, key=vals.get) == r["prediction"]
        cache[key] = vals
    return cache


def winner(z, ids):
    return max(ids, key=z.__getitem__)  # All shortlists retain the original chronology.


def load():
    questions = who(SCALE / "questions.jsonl")
    graphs = {r["qid"]: r for r in records(DEP / "routing/graphs.jsonl")}
    gseal = json.loads(read(DEP / "routing/graph_manifest.json"))
    for file, kind in [(DEP / "routing/graphs.jsonl", "graphs"), (SCALE / "questions.jsonl", "source_questions")]:
        assert HASHES[file.relative_to(RES).as_posix()] == gseal[kind + "_sha256"]
    labels = who(SCALE / "labels.jsonl")
    keys = who(TREE / "keys.jsonl", "id")
    inputs = who(TREE / "inputs.jsonl", "id")
    tree = {k: r["scores"]["tree"]["original"] for k, r in who(TREE / "predictions.jsonl", "id").items()}
    assert len(graphs) == 134 and questions.keys() == graphs.keys() == tree.keys() == labels.keys()
    cases = {}
    for q, g in graphs.items():
        order = tuple(g["order"])
        x, y = questions[q], inputs[q]
        assert (x["evidence"], x["instruction"], x["question_id"]) == (y["state"], y["instruction"], y["question_id"])
        assert [(c["id"], c["text"]) for c in x["candidates"]] == list(y["menu"].items())
        assert order == tuple(y["menu"]) == tuple(tree[q])
        assert x["group"] == keys[q]["group_id"] and labels[q]["gold"] == keys[q]["gold_ids"]
        gold, = labels[q]["gold"]
        assert gold in order
        edges = {(e["source"], e["target"]): tuple(e["evidence"]) for e in g["edges"]
                 if e["source"] in order and e["target"] in order and e["source"] != e["target"]}
        adj = {i: set(g["menus"][i]) - {i} for i in order}
        assert set(itertools.chain.from_iterable(edges)) <= set(order)
        assert {tuple(sorted(e)) for e in edges} == {tuple(sorted((i, j))) for i in order for j in adj[i]}
        assert sum(map(len, adj.values())) == 2 * len(edges)
        cases[q] = dict(ids=order, group=x["group"], gold=gold, tree=tree[q], edges=edges,
                        menus={k: tuple(v) for k,v in g["menus"].items()}, arms={})
    for file in (EXT / "analysis/paired.csv", HYB / "analysis/paired.csv"):
        for r in csv.DictReader(read(file).splitlines()):
            arm = r["arm"]
            if arm not in ARMS or r["model"] != "Kev-4B":
                continue
            c = cases[r["qid"]]
            t = tuple(json.loads(r["order"]))
            assert arm not in c["arms"] and t == tuple(i for i in c["ids"] if i in t)
            assert c["ids"] == tuple(json.loads(r["original_order"])) and json.loads(r["gold"]) == [c["gold"]]
            assert r["b"] in t and r["c"] in t
            c["arms"][arm] = (t, r["a"], r["b"], r["c"])
    assert all(set(c["arms"]) == set(ARMS) for c in cases.values())
    return cases


def neighbors(c, omit_phrase):
    ns = {i: set() for i in c["ids"]}
    for (i, j), tags in c["edges"].items():
        if not omit_phrase or set(tags) - {"phrase_reuse"}:
            ns[i].add(j)
            ns[j].add(i)
    return ns


def interval(contrasts, seed=SEED):
    # Equal trace weights, resampling complete original task groups.
    if not contrasts:
        return [None] * 3
    by_group = defaultdict(list)
    for group, value in contrasts:
        by_group[group].append(value)
    nums = np.array([sum(v) for v in by_group.values()], dtype=float)
    den = np.array([len(v) for v in by_group.values()])
    pick = np.random.default_rng(seed).integers(len(den), size=(R, len(den)))
    reps = nums[pick].sum(axis=1) / den[pick].sum(axis=1)
    return [float(nums.sum()/den.sum()), *map(float, np.quantile(reps, [.025, .975]))]


def diagnostics(cases, cache, model, omit_phrase):
    """Fix the two competitors before inspection of any short-list response."""
    paired, pool, positions = [], [], defaultdict(list)
    for q, c in cases.items():
        s = c["ids"]
        gold = c["gold"]
        z = cache[q, s]
        u, v = sorted(s, key=z.get, reverse=True)[:2]
        ns = neighbors(c, omit_phrase)
        lo, hi = sorted([s.index(u), s.index(v)])
        cells = defaultdict(lambda: [[], []])
        if model == "kev4":
            for t, a, b, _ in c["arms"].values():
                assert a == u and b == winner(z, t)
        for p, j in enumerate(s):
            if j in (u, v, gold):
                continue
            region = "before" if p < lo else "after" if p > hi else "between"
            z1 = cache[q, tuple(i for i in s if i != j)]
            delta = z1[u] - z1[v] - (z[u] - z[v])
            record = [int(z1[u] < z1[v] and z[u] > z[v]), abs(delta)]
            linked = int(j in (ns[u] | ns[v]))
            cells[region][linked].append(record)
            pool.append((linked, *record))
            positions[region].append(record[0])
        diffs = [np.mean(yes, axis=0)-np.mean(no, axis=0) for no, yes in cells.values() if no and yes]
        if diffs:
            paired.append((c["group"], np.mean(diffs, axis=0)))
    row = dict(model=model, graph="no_phrase_only" if omit_phrase else "all", paired_traces=len(paired),
               groups=len({g for g, _ in paired}))
    for idx, name in enumerate(("unlinked", "linked")):
        data = [x for x in pool if x[0] == idx]
        row[name + "_reversals"] = sum(x[1] for x in data)
        row[name + "_n"] = len(data)
    for pos in ("before","between","after"):
        row[pos + "_reversals"] = sum(positions[pos])
        row[pos + "_n"] = len(positions[pos])
    for idx, name, factor in [(0, "flip_diff_pp", 100), (1, "abs_margin_shift_diff", 1)]:
        stats = interval([(g, x[idx]*factor) for g, x in paired])
        for col, val in zip(("", "_low", "_high"), stats):
            row[name+col] = val
    return row

def interactions(c, q, cache, variant):
    """Scores from frozen neighborhood lists, NOT reverse-order binary comparisons.

    Direct: average margins from endpoints' two neighborhoods. Parent: also
    admit a missing edge when both nodes have a common earlier source.
    A parent remains evidence, whether or not the shortlist still contains it.
    """
    ids = c["ids"]
    ns = neighbors(c, variant == "no_phrase_only")
    parents = {i: {j for j in ns[i] if (j, i) in c["edges"]} for i in ids}
    links = {i: {} for i in ids}
    for i, j in itertools.combinations(ids, 2):
        centers = [i, j] if j in ns[i] else []
        if not centers and variant == "parent":
            centers = sorted(parents[i] & parents[j])
        if not centers:
            continue
        z = [cache[q, c["menus"][w]] for w in centers]
        margin = mean(a[i]-a[j] for a in z)
        links[i][j] = math.tanh(margin)
        links[j][i] = -links[i][j]
    # Fixed degrees. After pruning, never recompute the graph or renormalize it.
    return {i: {j: v / len(a) for j, v in a.items()} for i, a in links.items()}


def panel_scores(base, coef, t, lam):
    return {i: base[i]+lam*math.fsum(coef[i].get(j, 0.) for j in t) for i in t}


def reachable(c, coeff, t):
    """Optimistic ceiling for any antisymmetric correction and unbounded positive strength.

    A nonisolated gold can win by raising it on one edge. If gold is isolated,
    the full-degree-weighted mean in each rival component is preserved. Treat
    a tie as possible to avoid underestimating the ceiling. No gold in scoring.
    """
    g = c["gold"]
    if g not in t:
        return 0
    if set(coeff[g]).intersection(t):
        return 1
    todo = set(t) - {g}
    while todo:
        comp = {min(todo)}
        while True:
            more = set.union(*(set(coeff[i]) for i in comp)).intersection(todo) - comp
            if not more:
                break
            comp.update(more)
        todo.difference_update(comp)
        if sum(max(1, len(coeff[i])) * (c["tree"][i]-c["tree"][g]) for i in comp) > 1e-10:
            return 0
    return 1


def summarize(cases, proxy, arm, variant, strength, details):
    counts = Counter()
    diffs = []
    keyset = ("multi", "linked", "covered", "tree_B", "tree_miss_covered", "miss_linked",
              "optimistic_ceiling", "native_BC_gain", "native_gain_linked", "native_gain_tree_already",
              "native_BC_harm", "native_harm_linked", "proxy_A", "proxy_B", "proxy_C",
              "proxy_BC_gain", "proxy_BC_harm", "vs_tree_gain", "vs_tree_harm", "vs_tree_switch")
    assert strength >= 0
    for q, c in cases.items():
        t, _, native_b, native_c = c["arms"][arm]
        ids, base, g, co = c["ids"], c["tree"], c["gold"], proxy[q]
        full = panel_scores(base, co, ids, strength)
        short = panel_scores(base, co, t, strength)
        a, b, v = winner(full, ids), winner(full, t), winner(short, t)
        old = winner(base, t)
        linked = any(j in co[i] for i,j in itertools.combinations(t, 2))
        possible = reachable(c, co, t)
        assert (linked or v == old) and (possible or v != g)
        if strength == 0:
            assert old == v == b
        gain, harm = native_b != g == native_c, native_b == g != native_c
        miss = old != g and g in t
        flags = [len(t)>1, linked, g in t, old==g, miss, miss and linked, possible,
                 gain, gain and linked, gain and old==g, harm, harm and linked, a==g, b==g, v==g,
                 b!=g==v, b==g!=v, old!=g==v, old==g!=v, old!=v]
        counts.update(k for k, yes in zip(keyset, flags, strict=True) if yes)
        diffs.append((c["group"], 100*((v==g)-(old==g))))
        if strength == 1:
            details.append(dict(qid=q, selector=arm, graph=variant, shortlist=" ".join(t), gold=g,
                                has_edge=int(linked), optimistic_possible=possible, native_B=native_b,
                                native_C=native_c, tree_cached_B=old, proxy_A=a, proxy_B=b, proxy_C=v))
    diff, lo, hi = interval(diffs)
    return dict(selector=arm, graph=variant, strength=strength, n=len(cases),
                **{k: counts[k] for k in keyset}, delta_pp=diff, ci_low=lo, ci_high=hi)


def support(cases, cache4, route):
    """Count only chronological and reverse pairs in the selected homogeneous archives."""
    seen = set()
    for source in (cache4, route, scores(DEP/"final-out/predictions.jsonl"),
                   scores(EXT/"masprism/kev4/predictions.jsonl"), scores(EXT/"triage/kev4/predictions.jsonl"),
                   scores(HYB/"hybrid/kev4/predictions.jsonl")):
        seen.update((q, t) for q,t in source if len(t)==2)
    rows = []
    for arm in ("all", "any_shortlist", *ARMS):
        need = set()
        for q,c in cases.items():
            for i,j in c["edges"]:
                if arm == "all" or any(i in t and j in t for a, (t,*_) in c["arms"].items()
                                       if arm in (a, "any_shortlist")):
                    need.add((q, (i, j)))
        reverse = {(q, t[::-1]) for q,t in need}
        assert not need & reverse
        rows.append(dict(scope=arm, unique_edges=len(need), forward=len(need & seen), reverse=len(reverse & seen),
                         missing=len((need | reverse) - seen)))
    return rows


def controls(cases, cache):
    """Post-hoc readout comparisons. Fixed evidence scores are independent of eligibility."""
    rows = []
    frozen = defaultdict(dict)
    for q, c in cases.items():
        ids, base = c["ids"], c["tree"]
        reverse = ids[::-1]
        orderings = [reverse[k:]+reverse[:k] for k in range(len(ids))]
        assert len(orderings) == len(set(orderings))
        cycles = {i:mean(cache[q,u][i] for u in orderings) for i in ids}
        z = cache[q,ids]
        direct = interactions(c,q,cache,"direct")
        parent = interactions(c,q,cache,"parent")
        frozen[q]["tree_cached"] = base
        frozen[q]["native_cached"] = z
        frozen[q]["cycles_cached"] = cycles
        frozen[q]["chronological_first"] = {i:-p for p,i in enumerate(ids)}
        for name,src in [("native", z), ("cycles", cycles)]:
            for kind in ("all", "direct"):
                adjacent = {i:[j for j in ids if i!=j and (kind=="all" or j in direct[i])] for i in ids}
                # Global margins restricted to different support graphs, no neighborhood reading.
                co = {i:{j:math.tanh(src[i]-src[j])/len(adjacent[i]) for j in adjacent[i]} for i in ids}
                frozen[q][name+"_"+kind] = panel_scores(base,co,ids,1)
            frozen[q][name+"_sum"] = {i:base[i]+src[i] for i in ids}
            # Expected pair contribution after relabeling vertices within original degree groups.
            # The expected scores are ranked once, distinct from averaging correct counts across graphs.
            degrees = {i:len(direct[i]) for i in ids}
            sizes = Counter(degrees.values())
            pairs = Counter((degrees[i],degrees[j]) for i in ids for j in direct[i])
            def probability(i,j):
                d,e = degrees[i],degrees[j]
                return pairs[d,e] / (sizes[d]*(sizes[e]-int(d==e)))
            coef = {i:{j:probability(i,j)*math.tanh(src[i]-src[j])/degrees[i]
                       for j in ids if j!=i and degrees[i]} for i in ids}
            for i in ids:
                assert abs(sum(probability(i,j) for j in ids if i!=j)-degrees[i]) < 1e-8
            frozen[q][name+"_degree_expectation"] = panel_scores(base,coef,ids,1)
        for kind,co in [("local_direct",direct),("local_parent",parent)]:
            stable = panel_scores(base,co,ids,1)
            frozen[q][kind] = stable
            for arm,(t,a,b,v) in c["arms"].items():
                dyn = panel_scores(base,co,t,1)
                key = winner(stable,t)
                new = winner(dyn,t)
                rows.append(dict(qid=q,selector=arm,graph=kind,gold=c["gold"],tree_full=winner(base,ids),
                                 tree_short=winner(base,t),stable_short=key,dynamic_short=new,
                                 native_old=b,native_new=v,raw_shortlist=" ".join(t)))
    table("readout_cases.csv",rows)
    contrasts = []
    for graph in ("local_direct","local_parent"):
        for arm in ARMS:
            cohort = [z for z in rows if z["graph"]==graph and z["selector"]==arm]
            assert len(cohort)==len(cases)
            for against in ("dynamic_short","tree_short","native_new","earliest"):
                diffs, gain, harm = [], 0, 0
                for z in cohort:
                    ref = z[against] if against!="earliest" else z["raw_shortlist"].split()[0]
                    outcome = (z["stable_short"]==z["gold"])-(ref==z["gold"])
                    gain += int(outcome>0)
                    harm += int(outcome<0)
                    diffs.append((cases[z["qid"]]["group"],100* outcome))
                delta,lo,hi = interval(diffs)
                contrasts.append(dict(frozen=graph,selector=arm,against=against,gain=gain,harm=harm,
                                      delta_pp=delta,cluster_low=lo,cluster_high=hi))
    table("contrasts.csv",contrasts)
    out = []
    for arm in ("full", *ARMS):
        for rule in frozen[next(iter(frozen))]:
            count = Counter()
            d = []
            for q,c in cases.items():
                sub = c["ids"] if arm=="full" else c["arms"][arm][0]
                pred = winner(frozen[q][rule],sub)
                old = winner(c["tree"],sub)
                gold = c["gold"]
                count["correct"] += int(pred==gold)
                count["gain"] += int(pred==gold!=old)
                count["harm"] += int(pred!=gold==old)
                count["switch"] += int(pred!=old)
                d.append((c["group"],100*((pred==gold)-(old==gold))))
            delta,low,high=interval(d)
            out.append(dict(selector=arm,rule=rule,**count,delta_vs_tree_pp=delta,
                            low=low,high=high))
    table("controls.csv",out)


def composition(cases,cache,model):
    """Observed double deletions. Compare old scores and summed single-deletion estimates."""
    data = Counter()
    per_trace = defaultdict(list)
    examples = []
    for (q,t),zt in cache.items():
        c = cases[q]
        s,g=c["ids"],c["gold"]
        if len(s)-len(t)!=2 or g not in t or tuple(i for i in s if i in t)!=t:
            continue
        z = cache[q,s]
        a = winner(z,s)
        if a not in t:
            continue
        j,k = [i for i in s if i not in t]
        x,y = (cache[q,tuple(i for i in s if i!=h)] for h in (j,k))
        additive = {i:x[i]+y[i]-z[i] for i in t}
        old, new, estimate = a, winner(zt,t), winner(additive,t)
        data["n"]+=1
        data["changed"]+=new!=old
        data["old_matches"]+=old==new
        data["estimate_matches"]+=estimate==new
        data["predicted_switch"]+=estimate!=old
        data["switch_recovered"]+=estimate==new!=old
        data["unnecessary_switch"]+=estimate!=new==old
        data["orig_correct"]+=old==g
        data["joint_harm"]+=old==g!=new
        data["joint_gain"]+=old!=g==new
        both_kept = winner(x,x)==winner(y,y)==a
        data["both_single_retained_correct"]+=both_kept and old==g
        data["both_single_kept_but_joint_harm"]+=both_kept and old==g!=new
        per_trace[q].append((estimate==new)-(old==new))
        if both_kept and old==g!=new:
            examples.append([q,j,k,old,new,estimate])
    diff = interval([(cases[q]["group"],100*mean(vals)) for q,vals in per_trace.items()])
    return dict(model=model,traces=len(per_trace),**data,paired_pp=diff,examples=examples)

def label_shuffle(cases, cache, draws=2000):
    """Conditional graph checks. Only use global candidate logits observed for all nodes.
    Same random graph for both scoring sources; no unobserved local score is imputed.
    Each shuffled graph is a permutation of the original graph, not a new inference.
    """
    summaries = []
    arms = ("full", *ARMS)
    for condition in ("free", "within_degree"):
        rng = np.random.default_rng(SEED)
        totals = np.zeros((2,len(arms),draws+1), int)
        paired = defaultdict(list)
        changed = 0
        for q,c in cases.items():
            ids = c["ids"]
            gold = ids.index(c["gold"])
            rev = ids[::-1]
            orders = [rev[k:]+rev[:k] for k in range(len(ids))]
            z = np.array([[cache[q,ids][i] for i in ids],
                          [mean(cache[q,u][i] for u in orders) for i in ids]])
            r = np.tanh(z[:,:,None]-z[:,None,:])
            adj = np.array([[j in c["menus"][i] and i!=j for j in ids] for i in ids])
            degree = adj.sum(axis=1)
            p = np.tile(np.arange(len(ids)),(draws+1,1))
            blocks=[np.arange(len(ids))] if condition=="free" else [np.where(degree==d)[0] for d in np.unique(degree)]
            for block in blocks:
                p[1:,block] = block[np.argsort(rng.random((draws,len(block))),axis=1)]
            graph = adj[p[:,:,None], p[:,None,:]]
            if condition=="within_degree":
                assert np.all(graph.sum(axis=2)==degree)
            changed += np.any(graph[1:]!=adj,axis=(1,2)).sum()
            scores_all = (np.array([c["tree"][i] for i in ids])[None,None,:]
                          + np.einsum("dij,mij->mdi",graph,r) / np.maximum(graph.sum(axis=2),1)[None,:,:])
            for h, arm in enumerate(arms):
                t = ids if h==0 else c["arms"][arm][0]
                keep = [ids.index(i) for i in t]
                pred = np.asarray(keep)[np.argmax(scores_all[:,:,keep],axis=2)]
                hit = (pred==gold).astype(int)
                totals[:,h,:] += hit
                for m in range(2):
                    paired[m,h].append((c["group"],100*(hit[m,0]-hit[m,1:].mean())))
        for m,name in enumerate(("native_direct","cycles_direct")):
            for h,arm in enumerate(arms):
                actual = int(totals[m,h,0])
                reference = totals[m,h,1:]
                lo,hi = np.quantile(reference,[.025,.975])
                delta,dl,dh = interval(paired[m,h])
                summaries.append(dict(null=condition,score=name,arm=arm,draws=draws,
                    fraction_graphs_changed=changed/(draws*len(cases)),actual=actual,shuffled_mean=float(reference.mean()),
                    shuffled_q025=lo,shuffled_q975=hi,delta_pp=delta,cluster_low=dl,cluster_high=dh))
    table("shuffle.csv", summaries)

def main():
    cases = load()
    native = scores(SCALE/"kev4/predictions.jsonl")
    assert len(cases) == 134 and len({c["group"] for c in cases.values()}) == 124
    assert sum(winner(c["tree"], c["ids"]) == c["gold"] for c in cases.values()) == 26
    assert sum(winner(native[q,c["ids"]], c["ids"]) == c["gold"] for q,c in cases.items()) == 26
    route = scores(DEP/"route-out/predictions.jsonl")
    local = {**native, **route}
    seen = {(q,t) for q,c in cases.items() for t in c["menus"].values() if len(t)>1}
    assert len(seen) == 927 and seen <= local.keys()
    tree_footprint = json.loads(read(TREE/"summary.json"))
    assert HASHES[(TREE/"predictions.jsonl").relative_to(RES).as_posix()] in json.dumps(tree_footprint)
    controls(cases, local)
    label_shuffle(cases, native)
    diagnostics_rows, doubles = [], []
    for model in ("kev4","kev9","kev27"):
        cached = native if model=="kev4" else scores(SCALE/model/"predictions.jsonl")
        doubles.append(composition(cases,cached,model))
        for drop in (False,True):
            diagnostics_rows.append(diagnostics(cases, cached, model, drop))
    dump("composition.json",doubles)
    table("top_two.csv", diagnostics_rows)
    table("cache_coverage.csv", support(cases, native, route))
    counts, details = [], []
    for variant in ("direct", "no_phrase_only", "parent"):
        proxy = {q: interactions(c,q,local,variant) for q,c in cases.items()}
        for arm in ARMS:
            for strength in (0., .25, .5, 1., 2.):
                counts.append(summarize(cases,proxy,arm,variant,strength,details))
    table("replay.csv", counts)
    table("cases_lambda1.csv", details)
    info = dict(mode="secondary analysis of frozen scores, no inference", seed=SEED, resamples=R,
                eligible_graph_edges=sum(len(c["edges"]) for c in cases.values()),
                only_phrase=sum(set(tags)=={"phrase_reuse"} for c in cases.values() for tags in c["edges"].values()),
                traces=len(cases), groups=len({c["group"] for c in cases.values()}),
                native_neighborhoods=len(seen), archives_sha256=HASHES)
    dump("audit.json", info)
    print("Checked",len(cases),"traces,",len(seen),"neighborhoods,",len(counts),"descriptive rows.")


if __name__ == "__main__":
    main()

