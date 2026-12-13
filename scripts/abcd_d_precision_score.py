"""Check precision reruns against frozen D outputs and keep their summaries separate."""
import csv
from pathlib import Path
from abcd_d_freeze import OUT, digest, read, rows, save
from abcd_d_score import choose, csv_write


def main():
    folder = OUT/"precision"
    prior = {r["qid"]:r for f in (OUT/"gpu").glob("shard??.jsonl") for r in rows(f)}
    with (OUT/"gpu/switches.csv").open(encoding="utf-8-sig") as f:
        switches = {r["qid"]:r for r in csv.DictReader(f) if r["model"]=="tree"}
    assert len(switches)==3
    ref = read(OUT/"gpu/audit.json")["shards"][0]["identity"]
    grouping = read(folder/"grouping.json")
    assert grouping["runner"] == digest(Path(__file__).with_name("abcd_d_fp32_grouped.py"))
    assert len(grouping["checks"])==12 and max(grouping["checks"])<1e-5
    direct = read(folder/"direct_0097.json")
    report, repeated = [], []
    assert direct["qid"]=="ww-algorithm_generated-0097"
    for qid,r in switches.items():
        arm = r["arm"]
        for precision in ("bf16","fp32"):
            pred = read(folder/(precision+"_"+qid+".json"))
            h = pred["identity"]
            assert h["precision"] == precision and h["weights"] == ref["weights"] and h["revision"]==ref["revision"]
            assert h["base"]==ref["base_revision"] and h["inputs_sha256"]==ref["inputs"]
            assert h["matmul"]=="highest" and not (h["tf32_matmul"] or h["tf32_cudnn"] or h["autocast"])
            assert sum(h["params"].values()) == 4239527424
            if precision=="fp32":
                assert h["params"]=={"torch.float32":4239527424}
            else:
                assert h["params"]["torch.bfloat16"]==4238216192
            for k,v in h["scripts"].items():
                assert digest(Path(__file__).with_name(k))==v
            assert pred["qid"]==qid and pred["arm"]==arm
            for name,v in pred["views"].items():
                prev = prior[qid]["views"][name]
                assert v["input_ids_sha256"]==prev["input_ids_sha256"] and v["order"]==prev["order"]
                for m in ("native","tree"):
                    if precision=="bf16":
                        assert prev[m]["logits"]==v[m]["logits"]
                    if qid==direct["qid"] and precision=="fp32":
                        ordinary = direct["views"][name]
                        assert ordinary["input_ids_sha256"]==v["input_ids_sha256"]
                        assert ordinary[m]["choice"]==v[m]["choice"]
                        repeated.extend(abs(x-y) for x,y in zip(ordinary[m]["logits"],v[m]["logits"],strict=True))
            full = pred["views"]["full"]
            short = pred["views"][arm]
            a,b,c = choose(full,"tree",full["order"]),choose(full,"tree",short["order"]),choose(short,"tree",short["order"])
            if precision=="bf16":
                assert [a,b,c]==[r["a"],r["b"],r["c"]]
            def margin(view):
                z = dict(zip(view["order"],view["tree"]["logits"],strict=True))
                return z[r["b"]]-z[r["c"]]
            report.append(dict(qid=qid,arm=arm,precision=precision,gold=r["gold"],a=a,b=b,c=c,
                               changed=int(b!=c),step_i=r["b"],step_j=r["c"],
                               i_minus_j_full=margin(full),i_minus_j_short=margin(short)))
    assert len(repeated)==26 and max(repeated)<1e-5
    csv_write(folder/"comparison.csv",report)
    save(folder/"audit.json",dict(n=3,bf16_reproduce_exact=True, fp32_changed=sum(r["changed"] for r in report if r["precision"]=="fp32"),
                                 grouped_check_logits=len(repeated),grouped_check_max=max(repeated),
                                 sdpa_head_check_max=max(grouping["checks"]),
                                 torch_params_fp32=4239527424,
                                 inputs={p.name:digest(p) for p in folder.glob("*.json") if p.name!="audit.json"}))
    print((folder/"comparison.csv").read_text(encoding="utf-8-sig"))


if __name__=="__main__":
    main()
