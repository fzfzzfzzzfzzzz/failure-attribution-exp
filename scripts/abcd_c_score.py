"""Audit the frozen cross-architecture Who&When panel and compare matched decisions."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
from abcd_c import ARCHIVE, ROOT, sha, rows, write
from system_one_math_models import RELEASES

def table(path,items):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0].keys()))
        w.writeheader()
        w.writerows(items)

def interval(rs,values):
    groups=defaultdict(list)
    for r,v in zip(rs,values,strict=True):
        groups[r["group"]].append(v)
    if not groups:return [None,None,None]
    numer=np.array([sum(xs) for xs in groups.values()],dtype=float)
    den=np.array([len(xs) for xs in groups.values()])
    draw=np.random.default_rng(20261213).integers(0,len(groups),(10000,len(groups)))
    ratios=numer[draw].sum(axis=1)/den[draw].sum(axis=1)
    return [100*float(np.mean(values)),*map(float,np.quantile(100*ratios,[.025,.975]))]

def data():
    protocol=json.loads((ROOT/"protocol.json").read_bytes())
    assert sha(ROOT/"inputs.jsonl")==protocol["inputs_sha256"]
    assert sha(ARCHIVE/"questions.jsonl")==protocol["questions_sha256"]
    assert sha(ARCHIVE/"labels.jsonl")==protocol["labels_sha256"]
    inputs={r["qid"]:r for r in rows(ROOT/"inputs.jsonl")}
    keys={r["qid"]:r["gold"] for r in rows(ARCHIVE/"labels.jsonl") if r["dataset"]=="Who&When"}
    assert len(inputs)==134 and len({q["group"] for q in inputs.values()})==124 and inputs.keys()==keys.keys()
    for r in rows(ARCHIVE/"questions.jsonl"):
        if r["dataset"]!="Who&When":continue
        q=r["qid"]
        g,=keys[q]
        v=inputs[q]
        assert v["state"]==r["evidence"] and v["instruction"]==r["instruction"]
        assert v["options"]=={x['id']:x['id']+' | '+x['text'] for x in r["candidates"]}
        s=list(v["options"])
        assert v["views"]["original"]==s and v["views"]["reverse"]==s[::-1]
        assert v["views"]["single"]==next(x["order"] for x in r["views"] if x["arm"]=="single" and g in x["order"])
    return inputs,keys,protocol

def kev(inputs):
    path=ARCHIVE/"kev4/predictions.jsonl"
    seal=json.loads((path.parent/"complete.json").read_bytes())
    assert sha(path)==seal['predictions_sha256'] and seal['questions_sha256']==sha(ARCHIVE/"questions.jsonl")
    raw={(r["qid"],tuple(r["order"])):r for r in rows(path) if r["dataset"]=="Who&When"}
    preds={}
    for q,x in inputs.items():
        for arm,ids in x["views"].items():
            rec=raw[q,tuple(ids)]
            z=rec["logits"]
            assert rec['model']=='Kev-4B' and rec["prediction"]==ids[z.index(max(z))]
            preds[q,arm]=dict(order=ids,choice=rec["prediction"],probabilities=z,input_tokens=rec['tokens'])
    return preds

def external(d,model,inputs,protocol):
    dirs=[d] if (d/"complete.json").is_file() else sorted(p.parent for p in d.glob("shard*/complete.json"))
    seen={}
    checks=[]
    for path in dirs:
        info=json.loads((path/"complete.json").read_bytes())
        cfg=json.loads((path/"setup.json").read_bytes())
        assert cfg['inputs_sha256']==protocol["inputs_sha256"] and cfg["model"]==model
        assert cfg["revision"]==RELEASES[model][1]
        runner=Path(__file__).with_name("abcd_c_clef27.py" if model=="clef" else "abcd_c.py")
        helper=runner.with_name("system_one_math_27b.py" if model=="clef" else "system_one_math_models.py")
        spec=json.loads((ROOT/"clef27_protocol.json").read_bytes()) if model=="clef" else protocol
        assert sha(runner)==cfg["runner_sha256"]==spec["runner_sha256"]
        assert sha(helper)==cfg["helper_sha256" if model=="clef" else "adapter_sha256"]
        assert cfg["device"].startswith("cuda")
        assert info["setup_sha256"]==sha(path/"setup.json") and info["predictions_sha256"]==sha(path/"predictions.jsonl")
        checks.append(dict(folder=path.name,settings=cfg,seal=info))
        records=rows(path/"predictions.jsonl")
        assert len(records)==info["rows"]
        for rec in records:
            q,arm=rec["qid"],rec["arm"]
            assert (q,arm) not in seen and rec["model"]==model
            ids=inputs[q]['views'][arm]
            assert ids==rec['order'] and rec["output_tokens"]==0 and rec["input_tokens"]>0
            p=rec["probabilities"]
            assert len(p)==len(ids) and all(math.isfinite(x) and 0<=x<=1 for x in p) and abs(sum(p)-1.)<2e-5
            assert rec["choice"]==ids[rec["choice_index"]] and rec["choice_index"]==p.index(max(p))
            if model.startswith("sansi"):
                assert rec["loop_budget"]==len(rec["loop_probabilities"])==8 and p==rec["loop_probabilities"][-1]
            if model.startswith("clef"):
                assert rec["input_tokens"]<=16384
            seen[q,arm]=rec
    assert len(seen)==3*len(inputs),(model,len(seen))
    return seen,checks

def diagnostics(pred, audit):
    """Keep pilot and official predictions separate, and report rank ties explicitly."""
    out={}
    for name,z in pred.items():
        counts=defaultdict(int)
        for r in z.values():
            counts[r.get("batch_size",1)]+=1
        info=dict(rows=len(z),min_tokens=min(r["input_tokens"] for r in z.values()),
                  max_tokens=max(r["input_tokens"] for r in z.values()),by_batch_size=dict(counts))
        if name in audit:
            path=ROOT/"releases"/(name+".json")
            release=json.loads(path.read_bytes())
            assert (release["model"],release["revision"])==RELEASES[name] and release["hashes"]
            info.update(release_sha256=sha(path),files_verified=len(release["hashes"]))
        if name=="clef":
            v=json.loads((ROOT/name/"validation.json").read_bytes())
            first=z[v["qid"],"original"]
            assert v["match"] and v["batch"]==first["probabilities"]
            assert v["single"].index(max(v["single"]))==first["choice_index"]
            info.update(first_check=dict(qid=v["qid"],batch_size=first["batch_size"],
                        max_abs_delta=max(abs(x-y) for x,y in zip(v["batch"],v["single"],strict=True))))
        pilot=ROOT/"local_sansi_check"
        if name=="sansi-2.6b" and (pilot/"predictions.jsonl").is_file():
            settings=json.loads((pilot/"setup.json").read_bytes())
            assert all(settings[k]==audit[name][0]["settings"][k] for k in
                       ("revision","inputs_sha256","runner_sha256","adapter_sha256","loops"))
            local=rows(pilot/"predictions.jsonl")
            assert len(local)==len({(r["qid"],r["arm"]) for r in local})
            overlap=agree=0
            diff=[]
            for p in local:
                t=z[p["qid"],p["arm"]]
                assert p["order"]==t["order"] and p["input_tokens"]==t["input_tokens"]
                overlap+=1
                agree+=int(p["choice"]==t["choice"])
                diff.append(max(abs(x-y) for x,y in zip(p["probabilities"],t["probabilities"],strict=True)))
            info.update(local_pilot=dict(overlap=overlap,agree=agree,max_abs_delta=max(diff),
                        excluded_from_scoring=True,predictions_sha256=sha(pilot/"predictions.jsonl")))
            repeated=ROOT/"sansi-repeat"
            if (repeated/"audit.json").is_file():
                verify=json.loads((repeated/"audit.json").read_bytes())
                assert verify["gpu_main_sha256"]==sha(ROOT/name/"predictions.jsonl")
                assert verify["pilot_sha256"]==sha(pilot/"predictions.jsonl")
                assert verify["gpu_repeat_sha256"]==sha(repeated/"predictions.jsonl")
                assert sha(ROOT/name/"setup.json")==sha(repeated/"setup.json")
                other=rows(repeated/"predictions.jsonl")
                assert len(other)==len(local)
                for q,r in zip(local,other,strict=True):
                    assert (q["qid"],q["arm"])==(r["qid"],r["arm"])
                    t=z[r["qid"],r["arm"]]
                    assert all(r[k]==t[k] for k in ("order","choice","input_tokens","loop_probabilities","probabilities"))
                info["same_device_repeat"]=verify
        out[name]=info
    return out

def paired(inputs,keys,preds):
    out=[]
    for name,z in preds.items():
        for q,x in inputs.items():
            g,=keys[q]
            pre=z[q,'original']
            a=pre["choice"]
            raw=dict(zip(pre["order"],pre["probabilities"],strict=True))
            for arm in ("reverse","single"):
                post=z[q,arm]
                ids=post["order"]
                assert g in ids
                # B breaks exact ties using the original order, independent of new slot order.
                b=max((s for s in raw if s in ids),key=raw.get)
                c=post["choice"]
                new=dict(zip(ids,post["probabilities"],strict=True))
                strict=int(raw[b]>raw[c] and new[b]<new[c])
                assert b==a or a not in ids
                out.append(dict(model=name,qid=q,group=x["group"],arm=arm,gold=g,
                       order=" ".join(ids),removed=" ".join(v for v in raw if v not in ids),
                       a=a,b=b,c=c,original_kept=int(a in ids),switch=int(b!=c),strict_bc=strict,
                       a_correct=int(a==g),b_correct=int(b==g),c_correct=int(c==g),
                       original_tie=int(list(raw.values()).count(max(raw.values()))>1),
                       b_tie=int(sum(raw[s]==raw[b] for s in ids)>1),
                       post_tie=int(post["probabilities"].count(max(post["probabilities"]))>1),
                       original_tokens=pre['input_tokens'],post_tokens=post['input_tokens']))
    return out

def summarize(rs,subset):
    assert rs
    n=len(rs)
    correct=[r for r in rs if r["a_correct"]]
    row=dict(model=rs[0]["model"],arm=rs[0]["arm"],subset=subset,n=n,
             groups=len({r["group"] for r in rs}),original_kept=sum(r["original_kept"] for r in rs),
             a=sum(r["a_correct"] for r in rs),b=sum(r["b_correct"] for r in rs),c=sum(r["c_correct"] for r in rs),
             all_changed=sum(r['a']!=r['c'] for r in rs),
             ab_gain=sum(r['a']!=r['gold']==r['b'] for r in rs),ab_loss=sum(r['a']==r['gold']!=r['b'] for r in rs),
             bc_changed=sum(r["switch"] for r in rs),bc_gain=sum(r['b']!=r['gold']==r['c'] for r in rs),
             bc_loss=sum(r['b']==r['gold']!=r['c'] for r in rs),bc_wrong=sum(r['b']!=r['c'] and r['gold'] not in (r['b'],r['c']) for r in rs),
             gains=sum(r["a"]!=r["gold"]==r["c"] for r in rs),
             losses=sum(r["a"]==r["gold"]!=r["c"] for r in rs),
             wrong_switches=sum(r['a']!=r['c'] and r['gold'] not in (r['a'],r['c']) for r in rs),
             original_ties=sum(r['original_tie'] for r in rs),post_ties=sum(r['post_tie'] for r in rs),
             strict_bc=sum(r["strict_bc"] for r in rs),
             unique_bc_n=sum(not (r["b_tie"] or r["post_tie"]) for r in rs),
             unique_bc_changed=sum(r["switch"] and not (r["b_tie"] or r["post_tie"]) for r in rs))
    assert row["unique_bc_changed"]<=row["strict_bc"]<=row["bc_changed"]
    assert row["c"]-row["a"]==row["gains"]-row["losses"]
    assert row["bc_changed"]==row["bc_gain"]+row["bc_loss"]+row["bc_wrong"]
    assert row["ab_loss"]==0 and row["b"]-row["a"]==row["ab_gain"]
    assert row["all_changed"]==row["gains"]+row["losses"]+row["wrong_switches"]
    assert row["c"]-row["b"]==row["bc_gain"]-row["bc_loss"]
    for label,ss,vals in (("accuracy",rs,[r["a_correct"] for r in rs]),("ac_delta",rs,[r["c_correct"]-r["a_correct"] for r in rs]),
                      ("ac_switch",rs,[int(r['a']!=r['c']) for r in rs]),("harm",correct,[1-r['c_correct'] for r in correct])):
        val,lo,hi=interval(ss,vals)
        row.update({label+"_pct":val,label+"_lo":lo,label+"_hi":hi})
    return row

def main(args):
    inputs,keys,protocol=data()
    pred={"kev-4b":kev(inputs)}
    audit={}
    if not args.audit_reference:
        # The 27B version in the earlier program-task table is a prespecified additional replication.
        supplemental=json.loads((ROOT/"clef27_protocol.json").read_bytes())
        assert supplemental["inputs_sha256"]==protocol["inputs_sha256"]
        for m in protocol["models"]+[supplemental["model"]]:
            pred[m],audit[m]=external(ROOT/m,m,inputs,protocol)
    detailed=paired(inputs,keys,pred)
    summaries=[]
    for arm in ("reverse","single"):
        common={q for q in inputs if all(z[q,"original"]["choice"] in z[q,arm]["order"] for z in pred.values())}
        for name in pred:
            base=[r for r in detailed if r["arm"]==arm and r["model"]==name]
            for subset,selected in (("all",base),("own_choice_kept",[r for r in base if r["original_kept"]]),
                        ("common_choice_kept",[r for r in base if r["qid"] in common])):
                summary=summarize(selected,subset)
                summaries.append(summary)
                print(name,arm,subset,*(summary[k] for k in ["n","a","c","all_changed","gains","losses","wrong_switches"]))
    assert summaries[0]["a"]==26
    if args.audit_reference:return
    checks=diagnostics(pred,audit)
    assert len(detailed)==len(pred)*268
    output=ROOT/"analysis"
    output.mkdir(exist_ok=True)
    table(output/"paired.csv",detailed)
    table(output/"summary.csv",summaries)
    write(output/"audit.json",dict(archive_sha256=sha(ARCHIVE/"kev4/predictions.jsonl"),runs=audit,checks=checks,
          bootstrap="Resample complete original task groups 10000 times, seed 20261213. Unadjusted percentile intervals.",
          inputs_sha256=sha(ROOT/"inputs.jsonl"),paired_sha256=sha(output/"paired.csv"),
          summary_sha256=sha(output/"summary.csv"),scoring_sha256=sha(Path(__file__))))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit-reference",action="store_true")
    main(p.parse_args())
