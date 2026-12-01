"""Check qualitative judgments against the frozen dev pointers and literal source text."""
import argparse
from collections import Counter

from kev_final_confidence import ROOT
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl

EXPERIMENT = ROOT/"results/kev_unfinetuned_dev"
OUT = EXPERIMENT/"evaluation/witness_review"
NAMES = {"both":"先采用再纠正同一错误", "repeat":"沿用原错，被指为纠正",
         "corrected_only":"纠正原错，未见该步先采用", "mixed":"沿用一处错误并纠正另一处",
         "other":"同一错误的采用或纠正证据不足"}


def pointers(diag):
    same = {(r["trace_id"],r["candidate"],r["witness"]) for r in diag["same_witness_rows"]}
    losses = {}
    extra = set()
    for field,rows in diag["lost_fixes"].items():
        losses[field] = []
        for r in rows:
            tid = r["trace_id"]
            corrections = [(tid,sid,p["correction"]) for sid,p in r["pointers"].items() if p["correction"]!="none"]
            extra.update(corrections)
            losses[field].append((tid,corrections,r))
    return same, extra, losses


def main(partial):
    path = EXPERIMENT/"walks"/("diagnostics.partial.json" if partial else "diagnostics.json")
    diag = read_json(path)
    if not partial and diag["traces"] != 140:
        raise ValueError("Incomplete native cohort")
    same, extra, losses = pointers(diag)
    annotations = OUT/"notes.jsonl"
    rows = list(read_jsonl(annotations)) if annotations.exists() else []
    reviews = {(r["trace_id"],r["candidate"],r["witness"]):r for r in rows}
    if len(rows) != len(reviews):
        raise ValueError("Duplicate review")
    wanted = same|extra
    if partial:
        for k in sorted(wanted-reviews.keys()):
            print(*k, "shared" if k in same else "lost-fix only")
        print(f"{diag['traces']} traces, {len(same)} shared specific, {len(wanted-reviews.keys())} readings pending")
        return
    if reviews.keys() != wanted:
        raise ValueError(f"Missing/extra readings {sorted(wanted^reviews.keys())}")
    cases = {r["trace_id"]:r for r in read_jsonl(EXPERIMENT/"public_inputs.jsonl")}
    for (tid,candidate,witness),r in reviews.items():
        public = {s["step_id"]:s["content"] for s in cases[tid]["steps"]}
        public["task"] = cases[tid]["task_query"]
        if r["category"] not in NAMES or not r["assessment"].strip():
            raise ValueError("Incomplete reading")
        if not {candidate,witness}.issubset(q["sid"] for q in r["quotes"]):
            raise ValueError("Missing candidate or witness excerpt")
        if any(not q["text"] or q["text"] not in public[q["sid"]] for q in r["quotes"]):
            raise ValueError(f"Literal excerpt mismatch: {tid} {candidate} {witness}")
    summary = dict(traces=diag["traces"],disagreements=diag["evidence_disagreements"],
                   total_candidates=diag["evidence_candidates"],both_specific=diag["both_witnesses_specific"],
                   shared_candidates=len(same),shared_traces=len({k[0] for k in same}),
                   counts={c:sum(reviews[k]["category"]==c for k in same) for c in NAMES},
                   traces_per_category={c:len({k[0] for k in same if reviews[k]["category"]==c}) for c in NAMES},
                   distinct_correction_links_reviewed=len(wanted),scores={},
                   notes_sha256=sha256_file(annotations),diagnostics_sha256=sha256_file(path))
    none = Counter()
    for row in read_jsonl(EXPERIMENT/"walks/results.jsonl"):
        evidence = row["evidence"]
        if not evidence:
            continue
        for sid in (evidence["baseline"],evidence["challenger"]):
            ws = {w["kind"]:w for w in evidence["witnesses"] if w["candidate"]==sid}
            none["both_none"] += all(w["choice"]=="none" for w in ws.values())
            for kind,w in ws.items():
                none[kind+"_none"] += w["choice"]=="none"
                none[kind+"_tested"] += w["tested"]
                none[kind+"_tested_none"] += w["tested"] and w["choice"]=="none"
                none[kind+"_forced_none"] += not w["tested"]
    summary["pointer_none"] = dict(none)
    for field,xs in losses.items():
        details = []
        for tid,ks,r in xs:
            ds = [{**p, "candidate":s, "category":reviews[(tid,s,p["correction"])]["category"] if p["correction"]!="none" else None}
                  for s,p in r["pointers"].items()]
            details.append(dict(trace_id=tid,gold=r["gold"],initial=r["initial"],challenger=r["challenger"],
                                evidence_choice=r["evidence_choice"],candidates=ds,
                                same=any(k in same for k in ks),same_repeat=any(k in same and reviews[k]["category"]=="repeat" for k in ks),
                                any_repeat=any(reviews[k]["category"]=="repeat" for k in ks)))
        summary["scores"][field]=dict(lost=len(xs),same=sum(r["same"] for r in details),
                                     same_repeat=sum(r["same_repeat"] for r in details),any_repeat=sum(r["any_repeat"] for r in details))
        write_jsonl(OUT/(field+"_lost.jsonl"),details)
    write_json(OUT/"summary.json",summary)
    lines = ["# 原版 Kev 在开发集上的采用与纠正指针","",
             f"{summary['disagreements']} 条轨迹的初排与完整轨迹依赖追查终判不同，共比较 {summary['total_candidates']} 个候选。"
             f"有 {summary['both_specific']} 个候选的两种指针都指向具体步骤，其中 {len(same)} 个指向同一步，跨 {summary['shared_traces']} 条轨迹。","",
             "| 对同一步的原文复核 | 候选数 | 去重轨迹数 |","|---|---:|---:|"]
    for cat,name in NAMES.items():
        lines.append(f"| {name} | {summary['counts'][cat]} | {summary['traces_per_category'][cat]} |")
    lines.extend(["",f"采用指针有 {none['adoption_none']} 个为空，纠正指针有 {none['correction_none']} 个为空，两者同时为空有 {none['both_none']} 个。"
                  f"其中 {none['correction_forced_none']} 个候选已位于末步，两种指针都没有后续选项。"
                  f"实际查询的 {none['correction_tested']} 个纠正指针有 {none['correction_tested_none']} 个由 Kev 主动选空。","",
                  "| 原追查改对、证据终判丢失 | 条数 | 有双指同一步 | 同一步证实重复错误 | 任一纠正指针证实重复错误 |",
                  "|---|---:|---:|---:|---:|"])
    for field,title in (("gold_steps","严格标注"),("benchmark_gold_steps","原始可接受步骤")):
        s=summary["scores"][field]
        lines.append(f"| {title} | {s['lost']} | {s['same']} | {s['same_repeat']} | {s['any_repeat']} |")
    lines.extend(["","## 有具体纠正步骤的逐项判断",""])
    for key in sorted(wanted):
        r = reviews[key]
        scope = "两种指针指向同一步" if key in same else "单独复核丢失改对案例的纠正指针"
        lines.extend([f"### {r['trace_id']} · {r['candidate']} → {r['witness']}","",
                      f"{scope}。归类为{NAMES[r['category']]}。{r['assessment']}",""])
        for q in r["quotes"]:
            lines.extend([f"{q['sid']} 的原文摘录","","> "+q["text"].replace("\n","\n> "),""])
    lines.extend(["同一位助手逐项核对公开记录。同一条轨迹可能同时贡献多个候选；仅凭模型把同一步填入两栏不足以判断采用与纠正。"])
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)
