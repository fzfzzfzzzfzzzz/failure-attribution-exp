"""Check the qualitative readings against the frozen public traces and actual local winners."""
from collections import Counter

from kev_unfinetuned_dev_walks import RUN
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json


def main():
    out = RUN / "evaluation/route_review"
    diagnoses = read_json(RUN / "walks/diagnostics.json")
    cases = {c["trace_id"]:c for c in read_jsonl(RUN / "public_inputs.jsonl")}
    expected = {r["trace_id"]:r for r in diagnoses["strict_full_dependency_outside_top3"]
                if r["category"] == "offered_never_chosen"}
    local, final, cross = Counter(), Counter(), Counter()
    cited = 0
    seen = set()
    paths = sorted(out.glob("*.jsonl"))
    for path in paths:
        for row in read_jsonl(path):
            tid = row["trace_id"]
            if tid not in expected or tid in seen or not row["reading"].strip():
                raise ValueError(f"Unexpected or duplicate case {tid}")
            seen.add(tid)
            d = expected[tid]
            winners = {t["choice"] for t in d["turns"]}
            if (set(row["gold_steps"]) != set(d["gold_steps"]) or set(row["alternative_steps"]) != winners or
                    row["final_step"] != d["prediction"]):
                raise ValueError(f"Wrong candidate or final choice in {tid}")
            src = {s["step_id"]:s["content"] for s in cases[tid]["steps"]}
            src["task"] = cases[tid]["task_query"]
            for q in row["quotes"]:
                if not q["text"].strip() or q["text"] not in src[q["step"]]:
                    raise ValueError(f"Quote does not match public text in {tid}/{q['step']}")
            needed = winners | set(d["gold_steps"]) | {d["prediction"]}
            if not needed <= {q["step"] for q in row["quotes"]}:
                raise ValueError(f"Missing quote for a reviewed step in {tid}")
            cited += len(row["quotes"])
            a,b = row["local_category"],row["final_category"]
            if a not in ("A","B","C") or b not in ("A","B","C"):
                raise ValueError(f"Unexpected category in {tid}")
            local[a] += 1
            final[b] += 1
            cross[f"{a}_to_{b}"] += 1
    if seen != set(expected):
        raise ValueError(f"Missing readings for {sorted(set(expected)-seen)}")
    write_json(out/"summary.json",dict(status="passed", traces=len(seen), verbatim_quotes=cited,
               labels=dict(A="标注步骤明显出错，所比另一步未发现明确错误",B="所比另一步也有可核验错误",
                           C="仅凭日志难判断"),
               local_winners={a:local[a] for a in "ABC"}, final_predictions={a:final[a] for a in "ABC"},
               local_to_final=dict(cross), reading_source_sha256={p.name:sha256_file(p) for p in paths},
               diagnostics_sha256=sha256_file(RUN/"walks/diagnostics.json"),
               verifier_sha256=sha256_file(__file__)))


if __name__ == "__main__":
    main()
