"""Verify saved D2/D3 checkpoints and blind exports independently of held-out labels."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def records(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s]


def audit(root):
    splits=("dev","variants_dev","confirm","ood","real_confirm","who_regression","variants_confirm")
    pub={s:{(r["dataset"],r["qid"]):r for r in records(root/(s+".jsonl"))} for s in splits}
    state_dev={r["qid"]:r["gold"] for r in records(root/"labels/dev.jsonl")}
    results={}
    for family in ("train","train_k4"):
        dr=root/family
        frozen=json.loads((dr/"freeze.json").read_bytes())
        cks=frozen.get("checkpoint_hashes") or frozen["ck"]
        assert all(sha(dr/"checkpoints"/p)==h for p,h in cks.items())
        checked=0
        streams=0
        grouped=defaultdict(list)
        for s in splits:
            files=list((dr/"predictions"/s).glob("*.jsonl"))
            assert len(files)==len(cks)+int(family=="train")
            for fp in files:
                rs=records(fp)
                assert len(rs)==len(pub[s]) and {(r["dataset"],r["qid"]) for r in rs}==set(pub[s])
                expect=cks.get(fp.stem+".pt")
                for r in rs:
                    p=pub[s][r["dataset"],r["qid"]]
                    order=[c["id"] for c in p["candidates"]]
                    z=r["logits"]; n=r["native_logits"]
                    assert not (r.keys()&{"gold","state_values","final_value"}) and r["checkpoint_sha256"]==expect
                    assert order==r["order"] and len(z)==len(n)==len(order)
                    assert r["prediction"]==order[z.index(max(z))] and r["native_prediction"]==order[n.index(max(n))]
                    assert all(math.isfinite(v) for v in z+n)
                    assert r["K_train"]==r["K_test"]
                    assert (r["method"]!="M0" or (z==n and expect is None and r["state_prediction"] is None))
                    if r["method"]!="M0":
                        assert r["state_slots"]==3 and len(r["state_prediction"])==3 and all(0<=v<10 for v in r["state_prediction"])
                    if s=="dev" and r["method"]!="M0":
                        zsorted=sorted(z,reverse=True); nsorted=sorted(n,reverse=True)
                        grouped[r["training"]+"_"+r["method"]].append((max(abs(a-b) for a,b in zip(z,n)),
                            abs((zsorted[0]-zsorted[1])-(nsorted[0]-nsorted[1])), r["prediction"]!=r["native_prediction"]))
                checked+=len(rs);streams+=1
        logs={}
        for i in sorted((dr/"logs").glob("*.json")):
            x=json.loads(i.read_bytes())
            assert x["checkpoint_sha256"]==sha(dr/"checkpoints"/(i.stem+".pt"))
            m=i.stem.split("_")[1]
            wpos=m in ("M2","M4","M5","M4k4")
            assert x["first_grad"]["projection"]>0 and x["first_grad"]["answer"]>0
            assert (x["first_grad"]["state"]>0)==wpos and x["first_grad"]["loop"]>0
            stage=i.stem.split("_")[0]
            h=x["history"]
            assert len(h)==(16 if stage=="synth" else 4)
            assert all(z["examples"]==(960 if stage=="synth" else 384) for z in h)
            assert all(z["state_targets"]==(3*960 if stage=="synth" else 3*192) for z in h)
            before=x["checks"]; after=x.get("post") or before["post_training"]
            assert after["disabled_max_error"]==0 and after["padding_max_error"]<2e-4
            assert (after["reset_delta"]>0)==(after["observed_iterations"]>1)
            logs[i.stem]=dict(steps=x["steps"],params=x.get("params",x.get("parameters")),first_grad=x["first_grad"],
                post_check=after,elapsed_s=x["train_seconds"],per_epoch_examples=h[-1]["examples"],
                total_state_targets=sum(e["state_targets"] for e in h),first_answer_nll=h[0]["mean_answer_loss"],
                last_answer_nll=h[-1]["mean_answer_loss"],first_state_nll=h[0]["state_loss"],last_state_nll=h[-1]["state_loss"])
        results[family]=dict(streams=streams,checked_rows=checked,checkpoints_verified=len(cks),fit_logs=logs,
            development_readout={k:dict(mean_max_abs_logit_change=mean(x[0] for x in a),
                mean_abs_margin_change=mean(x[1] for x in a),fraction_top1_changed=mean(x[2] for x in a)) for k,a in grouped.items()})
    inter={}
    for f in sorted((root/"train_k4/intervention").glob("*.jsonl")):
        rs=records(f)
        assert len(rs)==128 and all(r["qid"]!=r["donor_qid"] and not (r.keys()&{"gold","state_values"}) for r in rs)
        index={r["qid"]:r for r in rs}
        assert all(index[r["donor_qid"]]["depth"]==r["depth"] for r in rs)
        inter[f.stem]=dict(correct={mode:sum(r["outcomes"][mode]["prediction"] in state_dev[r["qid"]] for r in rs) for mode in rs[0]["outcomes"]},
            changed_ids=sum(r["outcomes"]["own"]["prediction"]!=r["outcomes"]["same_depth_donor"]["prediction"] for r in rs),
            readout_max_error=max(r["faithful_reconstruction_max_delta"] for r in rs),n=len(rs))
    results["intervention"]=inter
    results["input_checks"]=dict(new_evaluation_gold_read=False,cache_evaluation="Reused frozen one-encoder features; live performance must be measured separately.")
    dest=root/"independent_training_audit.json"
    src=json.dumps(results,ensure_ascii=False,indent=2)+"\n"
    if dest.exists():
        assert dest.read_text(encoding="utf8")==src
    else:
        with dest.open("x",encoding="utf8") as file:
            file.write(src)
    for n in ("train","train_k4"):
        print(n,results[n]["streams"],results[n]["checked_rows"],results[n]["checkpoints_verified"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    audit(p.parse_args().root)
