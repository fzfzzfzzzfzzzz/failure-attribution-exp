"""Paired 4B/27B attribution on all 134 frozen original Who&When Hybrid menus."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json

from hybrid27_independent_analysis import HYBRID, OLD, ROOT, STUDY as REVIEW, load, predictions, rebuild, risk, save
from kev_pruning_score_20261210 import add_interval, bootstrap, require, rows, write_csv
from external_pruning_analysis import sha


STUDY = ROOT / "results/hybrid27_full_20261212"
RUN, OUT = STUDY/"kev27", STUDY/"analysis"
PATHS = ("000", "001", "010", "011", "100", "110", "111")
MODEL = ("4", "27")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def menu_ids(r):
    return tuple(json.loads(r["full_order"])), tuple(json.loads(r["short_order"]))


def source(qid, full, short, historic, reviewed):
    if len(short) == 1:
        return "forced_singleton"
    if short == full:
        return "full_menu"
    if (qid, short) in historic:
        return "archive_shortlist"
    return "previously_added_shortlist" if (qid, short) in reviewed else "new_shortlist"


def preflight():
    spec = load(OUT/"evaluation_protocol.json")["source_hashes"]
    files = dict(sample_all134_ab_csv=REVIEW/"analysis/all134_ab.csv", hybrid_shortlists=HYBRID/"menus.jsonl",
                 kev4_native=HYBRID/"kev4/predictions.jsonl", kev27_historical_archive=OLD/"kev27/predictions.jsonl",
                 kev27_conditional_review=REVIEW/"kev27/native/predictions.jsonl",
                 conditional_review_paired_csv=REVIEW/"analysis/paired.csv")
    require({k:sha(p) for k,p in files.items()} == spec, "Frozen source file changed")
    data, historic, four, questions = rebuild()
    reviewed = predictions(files["kev27_conditional_review"], "Kev-27B")
    panels = {r["qid"]:r for r in rows(RUN/"panels.jsonl")}
    protocol = load(RUN/"protocol.json")
    require(sha(RUN/"panels.jsonl") == protocol["panels_sha256"] and sha(RUN/"queries.jsonl") ==
            protocol["questions_sha256"] and sha(RUN/"controls.jsonl") == protocol["controls_sha256"], "Run seals")
    previous = {r["qid"]:r for r in csv_rows(REVIEW/"analysis/paired.csv")}
    published4 = {r["qid"]:r for r in csv_rows(HYBRID.parent/"analysis/paired.csv") if r["arm"] == "hybrid"}
    needed, new_keys = set(), set()
    for r in data:
        qid = r["qid"]
        full, short = menu_ids(r)
        p = panels[qid]
        origin = source(qid, full, short, historic, reviewed)
        require(p["source"] == origin and tuple(p["original_order"]) == full and
                tuple(p["order"]) == short and p["group"] == r["group"], f"Incorrect native source: {qid}")
        require((origin == "new_shortlist") == (previous[qid]["c27_source"] == "unmeasured"), qid)
        require(all(published4[qid][s] == r[s+"4"] for s in "abc"), "Historical 4B mismatch")
        r.update(c27_source=origin, c4_source="forced_singleton" if len(short)==1 else
                 ("full_menu" if full == short else "archive_shortlist"),
                 earliest=short[0], earliest_correct=(short[0] == r["gold"]))
        for suffix, reader in [("4",four),("27",historic)]:
            logits = dict(zip(full,reader[qid,full]["logits"],strict=True))
            ranked = sorted(full,key=logits.get,reverse=True)
            higher = ranked[:ranked.index(r["gold"])]
            r["gold_rank"+suffix] = len(higher)+1
            r["higher_ranked"+suffix] = json.dumps(higher)
            r["a"+suffix+"_retained"] = r["a"+suffix] in short
        needed.add((qid, full))
        if len(short) > 1:
            needed.add((qid, short))
        if origin == "new_shortlist":
            new_keys.add((qid, short))
    controls = {(c["qid"],tuple(c["order"])) for c in rows(RUN/"controls.jsonl")}
    qkeys = set()
    for r in rows(RUN/"queries.jsonl"):
        qid = r["qid"]
        require(r.keys() == questions[qid].keys() and all(r[k] == questions[qid][k] for k in r if k!="views"),
                "Original evidence, instruction or candidates changed")
        qkeys.update((qid,tuple(v["order"])) for v in r["views"])
    require(len(data) == 134 and len(panels) == 134 and len(new_keys) == 78 and len(controls) == 4
            and not (controls & new_keys) and qkeys == (controls | new_keys) and new_keys <= needed and
            controls <= set(historic), "Query coverage")
    require(Counter(r["c27_source"] for r in data) == protocol["sources"] and len(needed) == 236, "Source counts")
    return data, historic, four, reviewed, needed, qkeys


def same(x, y, fields):
    return all(x[k] == y[k] for k in fields)


def fill_c(data, historic, four, reviewed, needed, query_keys):
    run_seal = load(RUN/"native/complete.json")
    require(sha(RUN/"native/predictions.jsonl") == run_seal["predictions_sha256"]
            and sha(RUN/"queries.jsonl") == run_seal["questions_sha256"] and run_seal["rows"] == 82,
            "Unsealed native scores")
    fresh = predictions(RUN/"native/predictions.jsonl", "Kev-27B")
    joined = predictions(RUN/"joined_predictions.jsonl", "Kev-27B")
    require(set(fresh) == query_keys and set(joined) == needed, "Missing or extra native menu")
    native_fields = ("input_ids_sha256","tokens","logits","prediction")
    anchors = []
    for key in sorted(needed):
        r = joined[key]
        require(same(r, four[key], ("input_ids_sha256","tokens")), "Readers received different encodings")
        sources = [table[key] for table in (historic, reviewed, fresh) if key in table]
        require(sources and any(same(r,s,native_fields) for s in sources) and
                all(same(r,s,("input_ids_sha256","tokens","prediction")) for s in sources),
                f"Native overlap winner or encoding disagreement: {key}")
    for key in sorted(set(fresh)&(set(historic)|set(reviewed))):
        control = historic.get(key) or reviewed[key]
        require(same(fresh[key],control,("input_ids_sha256","tokens","prediction")),
                f"Calibration winner or encoding changed: {key}")
        anchors.append(dict(qid=key[0],order=json.dumps(key[1]),is_target_menu=key in needed,
                            input_ids_sha256=control["input_ids_sha256"],historical_logits_exact=control["logits"]==fresh[key]["logits"],
                            max_abs_logit_difference=max(abs(a-b) for a,b in zip(control["logits"],fresh[key]["logits"],strict=True))))
    for r in data:
        full, short = menu_ids(r)
        qid, gold = r["qid"], r["gold"]
        base = joined[qid, full]
        full_logits = dict(zip(full, base["logits"], strict=True))
        require(base["prediction"] == r["a27"] and max(short, key=full_logits.get) == r["b27"], "A/B changed")
        r["c27"] = short[0] if len(short) == 1 else joined[qid, short]["prediction"]
        for m in MODEL:
            for stage in "abc":
                r[stage+m+"_correct"] = r[stage+m] == gold
            r["path"+m] = "".join(str(int(r[s+m+"_correct"])) for s in "abc")
            require(r["path"+m] in PATHS and (r["a"+m] not in short or r["b"+m] == r["a"+m]), "Invalid path")
            r["harm"+m] = r["strict"+m] and r["c"+m] != gold
        if len(short) == 1:
            require(r["b4"] == r["c4"] == r["b27"] == r["c27"] == r["earliest"], "Singleton disagrees")
        if full == short:
            require(all(r["a"+m] == r["b"+m] == r["c"+m] for m in MODEL), "Unchanged menu disagrees")
        r["gain4"] = r["path4"] in {"001","011"}
        r["gain27"] = r["path27"] in {"001","011"}
        r["loss4"] = r["path4"] in {"100","110"}
        r["loss27"] = r["path27"] in {"100","110"}
    require(len(anchors) == 4, "Expected four repeated anchors")
    return anchors


def head_to_head(name, left, right, data, ci):
    l = [r[left] for r in data]
    rr = [r[right] for r in data]
    pairs = Counter(zip(l, rr))
    result = dict(comparison=name,left=left,right=right,traces=len(data),left_correct=sum(l),right_correct=sum(rr),
                  both_correct=pairs[True,True],left_only=pairs[True,False],right_only=pairs[False,True],
                  neither=pairs[False,False])
    add_interval(result,"left_minus_right",ci([int(x)-int(y) for x,y in zip(l,rr)]))
    return result


def relation(r, s):
    x,y = r[s+"4_correct"], r[s+"27_correct"]
    if x == y:
        return "both_right" if x else "both_wrong"
    return "4_only" if x else "27_only"


def discordance_pattern(r):
    a, b, c = (relation(r, s) for s in "abc")
    if c.startswith("both"):
        return "terminal_agreement"
    if b == "both_right":
        return "B_both_right_one_harmed_at_C"
    if b == "both_wrong":
        return "B_both_wrong_one_rescued_at_C"
    if b != c:
        return "B_advantage_reversed_at_C"
    if a == b:
        return "same_accuracy_advantage_at_A_B_C"
    if a.startswith("both"):
        return "A_"+a+"_split_at_B_persisted_at_C"
    return "A_advantage_reversed_at_B_persisted_at_C"


def ids(rs):
    return json.dumps([r["qid"] for r in rs], ensure_ascii=False)


def summaries(data):
    ci = bootstrap(data)
    accuracy, changes, contrasts, delta_changes = [], [], [], []
    for m in MODEL:
        for s in "abc":
            vals = [r[s+m+"_correct"] for r in data]
            row = dict(reader=m,stage=s.upper(),correct=sum(vals),total=len(data))
            add_interval(row,"accuracy",ci(vals))
            accuracy.append(row)
        for x,y in ("ab","bc","ac"):
            first, last = x+m, y+m
            row = head_to_head(f"{m}_{x}_to_{y}",last+"_correct",first+"_correct",data,ci)
            row.update(reader=m,begin=x.upper(),end=y.upper(),gains=row["left_only"],losses=row["right_only"],
                       wrong_switch=sum(not r[first+"_correct"] and not r[last+"_correct"] and
                                        r[first] != r[last] for r in data))
            changes.append(row)
    cross_choices = []
    for s in "abc":
        contrasts.append(head_to_head("27_minus_4_at_"+s,s+"27_correct",s+"4_correct",data,ci))
        both_wrong = [r for r in data if not r[s+"4_correct"] and not r[s+"27_correct"]]
        same_wrong = sum(r[s+"4"] == r[s+"27"] for r in both_wrong)
        cross_choices.append(dict(stage=s.upper(),same_step=sum(r[s+"4"] == r[s+"27"] for r in data),
                                  both_correct=sum(r[s+"4_correct"] and r[s+"27_correct"] for r in data),
                                  both_wrong_same_step=same_wrong,both_wrong_different_steps=len(both_wrong)-same_wrong))
    for m in MODEL:
        contrasts.append(head_to_head("earliest_minus_"+m+"_C","earliest_correct","c"+m+"_correct",data,ci))
    for x,y in ("ab","bc","ac"):
        values = [(int(r[y+"27_correct"]) - int(r[x+"27_correct"])) -
                  (int(r[y+"4_correct"]) - int(r[x+"4_correct"])) for r in data]
        row = dict(comparison=f"(27B {y.upper()}-{x.upper()}) minus (4B {y.upper()}-{x.upper()})",
                   sum_trace_deltas=sum(values),traces=len(data))
        add_interval(row,"difference",ci(values))
        delta_changes.append(row)
    gain_detail = []
    for m in MODEL:
        for p in PATHS:
            sub = [r for r in data if r["path"+m] == p]
            gain_detail.append(dict(reader=m,path=p,n=len(sub),original_answer_retained=sum(r["a"+m+"_retained"] for r in sub),
                                    gold_retained=sum(r["gold_retained"] for r in sub),
                                    gold_rank_counts=json.dumps(dict(sorted(Counter(r["gold_rank"+m] for r in sub).items()))),
                                    qids=ids(sub)))
    paths = [dict(path=p,kev4=sum(r["path4"] == p for r in data),kev27=sum(r["path27"] == p for r in data))
             for p in PATHS]
    cells = []
    for p4,p27 in product(PATHS, repeat=2):
        sub = [r for r in data if r["path4"] == p4 and r["path27"] == p27]
        cells.append(dict(path4=p4,path27=p27,count=len(sub),qids=ids(sub)))
    overlaps = []
    for event in ("gain", "loss"):
        for four,big in product((False,True), repeat=2):
            sub = [r for r in data if r[event+"4"] == four and r[event+"27"] == big]
            overlaps.append(dict(ac_event=event,kev4=four,kev27=big,count=len(sub),qids=ids(sub)))
    groups = defaultdict(list)
    for r in data:
        r["final_agreement"] = relation(r, "c")
        r["terminal_disagreement_path"] = discordance_pattern(r)
        if r["final_agreement"] in {"4_only","27_only"}:
            groups[r["final_agreement"],r["terminal_disagreement_path"]].append(r)
    drivers = [dict(final_winner=winner,pattern=pattern,count=len(rs),qids=ids(rs))
               for (winner,pattern),rs in sorted(groups.items())]
    require(sum(r["count"] for r in cells) == 134 and sum(r["count"] for r in drivers) ==
            contrasts[2]["left_only"] + contrasts[2]["right_only"], "Cross-model totals")
    return dict(accuracy=accuracy,within_stages=changes,model_contrasts=contrasts,
                paired_change_differences=delta_changes,path_counts=paths,path_intersections=cells,
                change_overlap=overlaps,terminal_disagreements=drivers,path_details=gain_detail,cross_model_steps=cross_choices)


def examples(data):
    chosen = {}
    for r in data:
        if r["gain4"] and r["gain27"]:
            chosen.setdefault("both_gain_"+r["path4"]+"_"+r["path27"],r)
        if r["loss4"] and r["loss27"]:
            chosen.setdefault("both_lose_"+r["path4"]+"_"+r["path27"],r)
        if r["final_agreement"] in {"4_only","27_only"}:
            chosen.setdefault(r["final_agreement"]+"_"+r["terminal_disagreement_path"],r)
        if r["harm4"] or r["harm27"]:
            chosen["protected_harm_"+r["qid"]] = r
    results = []
    for why,r in chosen.items():
        subset = "Hand-Crafted" if "handcrafted" in r["qid"] else "Algorithm-Generated"
        path = ROOT/"vendor/who_when/Who&When"/subset/(str(int(r["qid"].split("-")[-1]))+".json")
        raw = load(path)
        chosen_ids = {r[s+m] for s in "abc" for m in MODEL} | {r["gold"]}
        steps = []
        for sid in sorted(chosen_ids):
            msg = raw["history"][int(sid[1:])-1]
            steps.append(dict(id=sid,actor=msg.get("name") or msg["role"],excerpt=msg["content"][:400]))
        results.append(dict(reason=why,qid=r["qid"],question=r["question"],shortlist=json.loads(r["short_order"]),
                            gold=r["gold"],kev4=[r[s+"4"] for s in "abc"],kev27=[r[s+"27"] for s in "abc"],
                            accepted_reason=raw.get("mistake_reason"),steps=steps,source=path.relative_to(ROOT).as_posix()))
    return results


def write_index(data):
    lines = ["# 哪些轨迹在候选筛选和重新打分后改判", "",
             "A 为完整名单首选，B 在 Hybrid 名单上沿用完整名单分数，C 在同一名单上重新打分。"
             "下列编号链接到原始执行记录。† 表示本轮补齐了该轨迹的 27B 短名单分数，星号表示两模型从 A 到 C 的正误变化方向相反。", ""]
    labels = {"011":"筛选改对，重打分保住","001":"只在重打分时改对","010":"筛选改对，重打分又改错",
              "100":"筛选删掉标注而改错","110":"标注仍在，重打分改错"}
    def link(r):
        qid = r["qid"]
        handcrafted = "handcrafted" in qid
        tag = ("HC" if handcrafted else "AG")+"-"+qid.split("-")[-1]
        subset = "Hand-Crafted" if handcrafted else "Algorithm-Generated"
        href = f"../../../vendor/who_when/Who%26When/{subset}/{int(qid.split('-')[-1])}.json"
        flags = "†" if r["c27_source"] == "new_shortlist" else ""
        if (r["gain4"] and r["loss27"]) or (r["loss4"] and r["gain27"]):
            flags += "＊"
        return f"[{tag}]({href}){flags}"
    def cases(rs):
        return "、".join(link(r) for r in rs) if rs else "无"
    for m in MODEL:
        lines.extend([f"## KEV-{m}B", ""])
        for p,desc in labels.items():
            rs = [r for r in data if r["path"+m] == p]
            words = " → ".join("对" if bit=="1" else "错" for bit in p)
            lines.extend([f"**{words}（{desc}，{len(rs)} 条）**", "", cases(rs), ""])
        stable = [sum(r["path"+m] == p for r in data) for p in ("111","000")]
        lines.extend([f"另有 {stable[0]} 条三次均正确、{stable[1]} 条三次均错误。两次错误可能选中不同步骤。", ""])
    lines.extend(["## 两种模型最终都改对或都改错的轨迹", ""])
    for event,title in [("gain","均改对"),("loss","均改错")]:
        groups = defaultdict(list)
        for r in data:
            if r[event+"4"] and r[event+"27"]:
                groups[r["path4"],r["path27"]].append(r)
        for (p4,p27),rs in sorted(groups.items()):
            lines.extend([f"**{title}，4B {labels[p4]}，27B {labels[p27]}（{len(rs)} 条）**", "",cases(rs),""])
    lines.extend(["## 两种模型在同一条轨迹上向相反方向改变正误", ""])
    for x,y,stage in [("a","c","全名单到终判"),("a","b","筛选阶段"),("b","c","重新打分阶段")]:
        for winner,loser in [("4","27"),("27","4")]:
            rs = [r for r in data if not r[x+winner+"_correct"] and r[y+winner+"_correct"] and
                  r[x+loser+"_correct"] and not r[y+loser+"_correct"]]
            lines.extend([f"**{stage}，{winner}B 改对且 {loser}B 改错（{len(rs)} 条）**", "", cases(rs), ""])
    lines.append("[全部 134 条的 A/B/C 步号、标注初排名次及短名单](paired.csv) · [两模型的全部正误路径交叉](path_intersections.csv)")
    (OUT/"changed_cases.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check-inputs",action="store_true")
    opts = arg.parse_args()
    data, historic, four, reviewed, needed, query_keys = preflight()
    if opts.check_inputs:
        print(json.dumps(dict(traces=len(data),arrival=Counter(r["c27_source"] for r in data),
                              earliest_hits=sum(r["earliest_correct"] for r in data))))
        return
    anchors = fill_c(data,historic,four,reviewed,needed,query_keys)
    tables = summaries(data)
    OUT.mkdir(exist_ok=True,parents=True)
    for name,table in tables.items():
        write_csv(OUT/(name+".csv"),table)
    write_csv(OUT/"paired.csv",data)
    write_csv(OUT/"replay_anchors.csv",anchors)
    write_index(data)
    eligible = {m:[r for r in data if r["strict"+m]] for m in MODEL}
    common = [r for r in data if r["strict4"] and r["strict27"]]
    save(OUT/"protected_harms.json", {m:dict(strict=risk(eligible[m],"harm"+m),
                                        common=risk(common,"harm"+m)) for m in MODEL})
    save(OUT/"examples.json",examples(data))
    save(OUT/"audit.json",dict(n=134,groups=len({r["group"] for r in data}),gold_covered=sum(r["gold_retained"] for r in data),
                               included_27b_sources=Counter(r["c27_source"] for r in data),required_native_inputs=len(needed),
                               fresh_inputs=len(query_keys),anchors=len(anchors),exact_anchors=sum(a["historical_logits_exact"] for a in anchors),
                               largest_anchor_logit_difference=max(a["max_abs_logit_difference"] for a in anchors),singleton_forwards=0,
                               checked_4b_historical_rows=len(data),model_input_match_count=len(needed),
                               seed=20261210,paired_group_draws=10000,
                               protocol_sha256=sha(OUT/"evaluation_protocol.json"),runner_protocol_sha256=sha(RUN/"protocol.json"),
                               fresh_prediction_sha256=sha(RUN/"native/predictions.jsonl"),
                               joined_prediction_sha256=sha(RUN/"joined_predictions.jsonl"),paired_sha256=sha(OUT/"paired.csv")))
    print(json.dumps(tables["model_contrasts"]))


if __name__ == "__main__":
    main()
