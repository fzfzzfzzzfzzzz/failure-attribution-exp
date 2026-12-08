"""Score the frozen parent-channel development experiment, resampling programs across seeds."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/system_one_parent_20261203"
OLD_DEV = ROOT / "results/system_one_d123_20261202/cache_index/dev"
CONFIG = ROOT / "configs/system_one_parent_20261203.json"
ARMS = ("answer", "fixed", "parent")
COND = ("own","identity","mask","same_depth_donor","self_argmax_shift")
PAIRS = (("parent","native"),("parent","answer"),("parent","fixed"),
         ("fixed","answer"),("answer","native"),("fixed","native"))


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]


def by_id(rows):
    mapped={r["qid"]:r for r in rows}
    assert len(mapped)==len(rows)
    return mapped


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path,records):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def decode(z,order,gold):
    z=np.asarray(z,dtype=np.float64)
    assert z.shape==(len(order),) and len(set(order))==len(order) and gold in order and np.isfinite(z).all()
    pred=order[int(z.argmax())]
    u=z-z.max()
    nll=float(np.log(np.exp(u).sum())-u[order.index(gold)])
    return dict(prediction=pred,correct=int(pred==gold),p_gold=float(np.exp(-nll)),nll=nll)


def dist(p):
    p=np.asarray(p,dtype=np.float64)
    assert p.shape==(10,) and np.isfinite(p).all() and p.min()>=0 and abs(p.sum()-1)<1e-5
    return p


def close(a,b,atol=2e-6):
    assert np.allclose(a,b,rtol=0,atol=atol), (np.max(abs(np.array(a)-np.array(b))),atol)


def long_records(cfg,hashes):
    metapath=DATA/"metadata/dev.jsonl"
    labpath=DATA/"metadata/labels/dev.jsonl"
    pub=by_id(read(metapath)); labels=by_id(read(labpath))
    oldfiles=sorted(OLD_DEV.glob("rows_*.jsonl"))
    assert oldfiles
    native=by_id([r for f in oldfiles for r in read(f)])
    for f in (metapath,labpath,*oldfiles):
        hashes[str(f.relative_to(ROOT))]=sha(f)
    assert set(pub)==set(labels)==set(native)
    assert len(pub)==cfg["data"]["development_programs"]==len({r["base_id"] for r in pub.values()})
    assert all(r["split"]=="dev" for r in [*pub.values(),*labels.values(),*native.values()])
    assert set(r["donor_qid"] for r in pub.values())==set(pub)
    assert {depth:sum(r["depth"]==depth for r in pub.values()) for depth in cfg["data"]["depths"]}=={1:32,2:32,4:32,8:32}
    complete=DATA/"run/training_complete.json"
    identities=json.loads(complete.read_bytes())
    assert identities["protocol_sha256"]==sha(CONFIG)
    hashes[str(complete.relative_to(ROOT))]=sha(complete)
    export=DATA/"run/predictions/dev/complete.json"
    exported=json.loads(export.read_bytes())
    assert exported["n"]==len(pub)
    hashes[str(export.relative_to(ROOT))]=sha(export)
    allrows=[]
    for arm in ARMS:
        for seed in cfg["common_design"]["seed"]:
            file=DATA/f"run/predictions/dev/{arm}_s{seed}.jsonl"
            predictions=by_id(read(file))
            assert set(predictions)==set(pub)
            hashes[str(file.relative_to(ROOT))]=sha(file)
            assert exported["files"][file.name]==hashes[str(file.relative_to(ROOT))]
            for qid,r in predictions.items():
                q,l,m0=pub[qid],labels[qid],native[qid]
                assert r["dataset"]==q["dataset"]==l["dataset"] and r["base_id"]==q["base_id"]
                assert r["depth"]==q["depth"]==l["depth"] and r["branch"]==arm and r["seed"]==seed
                assert r["split"]=="dev" and r["checkpoint_sha256"]==identities["checkpoints"][f"{arm}_s{seed}.pt"]
                assert r["parent_index"]==q["parent_index"] and r["order"]==m0["order"]
                order,gold=r["order"],l["gold"][0]
                assert len(l["gold"])==1
                val=l["parent_value"]
                assert l["state_values"][q["parent_index"]]==val
                close(r["native_logits"],m0["native_logits"])
                base=decode(r["native_logits"],order,gold)
                assert base["prediction"]==m0["prediction"]
                p=dist(r["parent_probability"])
                line=np.asarray(r["line_probabilities"])
                assert line.shape==(9,10)
                close(line[q["parent_index"]],p)
                own_digit=int(p.argmax())
                donor=r["donor_qid"]
                assert donor==q["donor_qid"] and donor!=qid and pub[donor]["depth"]==q["depth"]
                donor_p=dist(predictions[donor]["parent_probability"])
                donor_digit=int(donor_p.argmax())
                assert set(r["conditions"])==set(COND)
                own_raw=r["conditions"]["own"]
                own=decode(own_raw["logits"],order,gold)
                for c in COND:
                    k=r["conditions"][c]
                    d=dist(k["channel_probability"])
                    valid_digit=c!="mask"
                    new_digit=int(d.argmax()) if valid_digit else None
                    target={"own":p,"identity":p,"mask":np.ones(10)/10,
                            "same_depth_donor":donor_p,"self_argmax_shift":np.roll(p,1)}[c]
                    close(d,target)
                    recomputed=np.array(r["direct_logits"])+np.asarray(r["channel_coefficients"])@(d-.1)
                    close(k["logits"],recomputed,atol=2e-5)
                    answer=decode(k["logits"],order,gold)
                    assert k["prediction"]==answer["prediction"]
                    if c=="identity":
                        close(k["logits"],own_raw["logits"])
                        assert answer["prediction"]==own["prediction"]
                    allrows.append(dict(dataset=r["dataset"],qid=qid,base_id=q["base_id"],depth=q["depth"],
                        arm=arm,seed=seed,condition=c,order=order,gold=gold,
                        parent_index=q["parent_index"],parent_also_fixed=q["parent_index"] in q["fixed_indices"],
                        parent_value=val,final_digit=l["final_digit"],own_parent_prediction=own_digit,
                        own_parent_correct=int(own_digit==val),own_parent_gold_mass=float(p[val]),
                        channel_parent_prediction=new_digit,channel_parent_correct=int(new_digit==val) if valid_digit else None,
                        channel_parent_gold_mass=float(d[val]),donor_qid=donor,donor_parent_value=labels[donor]["parent_value"],
                        donor_parent_prediction=donor_digit,donor_pred_equals_receiver=donor_digit==own_digit,
                        donor_true_equals_receiver=labels[donor]["parent_value"]==val,
                        native_prediction=base["prediction"],native_correct=base["correct"],
                        native_p_gold=base["p_gold"],native_nll=base["nll"],
                        own_prediction=own["prediction"],own_correct=own["correct"],own_p_gold=own["p_gold"],own_nll=own["nll"],
                        **answer,flipped_from_own=int(own["prediction"]!=answer["prediction"]),
                        fixed_vs_own=int(not own["correct"] and answer["correct"]),
                        harmed_vs_own=int(own["correct"] and not answer["correct"]),
                        delta_p_gold_vs_own=answer["p_gold"]-own["p_gold"],delta_nll_vs_own=answer["nll"]-own["nll"],
                        fixed_vs_native=int(not base["correct"] and answer["correct"]),
                        harmed_vs_native=int(base["correct"] and not answer["correct"])))
    return allrows,pub


def groups(depth):
    return ["all",f"depth_{depth}"]+(["depth_gt_1"] if depth>1 else [])


def joint_count(rows,field):
    valid=[r for r in rows if r[field] is not None]
    return {f"{field}_{pc}_answer_{ac}":sum(r[field]==pc and r["correct"]==ac for r in valid)
            for pc in (0,1) for ac in (0,1)}


def mean(rows,col):
    return float(np.mean([r[col] for r in rows]))


def totals(rows):
    n=len(rows)
    out=dict(n_programs=len({r["base_id"] for r in rows}),n_seed_programs=n,
             native_correct=sum(r["native_correct"] for r in rows),own_correct=sum(r["own_correct"] for r in rows),
             final_correct=sum(r["correct"] for r in rows),final_accuracy=mean(rows,"correct"),
             own_parent_correct=sum(r["own_parent_correct"] for r in rows),own_parent_n=n,
             own_parent_accuracy=mean(rows,"own_parent_correct"))
    present=[r for r in rows if r["channel_parent_correct"] is not None]
    out.update(channel_parent_correct=sum(r["channel_parent_correct"] for r in present),channel_parent_n=len(present),
               channel_parent_accuracy=mean(present,"channel_parent_correct") if present else None)
    for ref in ("native","own"):
        before=out[ref+"_correct"]
        fixed=sum(r["fixed_vs_"+ref] for r in rows)
        harmed=sum(r["harmed_vs_"+ref] for r in rows)
        flips=sum(r["prediction"]!=r[ref+"_prediction"] for r in rows)
        out.update({f"{ref}_both_correct":before-harmed,f"{ref}_both_wrong":n-before-fixed,
                    f"{ref}_wrong_to_correct":fixed,f"{ref}_original_wrong":n-before,
                    f"{ref}_w2c_rate":fixed/(n-before) if n>before else None,
                    f"{ref}_correct_to_wrong":harmed,f"{ref}_original_correct":before,
                    f"{ref}_c2w_rate":harmed/before if before else None,
                    f"{ref}_top1_flips":flips,f"{ref}_top1_flips_fraction":flips/n,
                    f"{ref}_wrong_to_different_wrong":flips-fixed-harmed})
    out.update(joint_count(rows,"own_parent_correct"))
    out.update(joint_count(rows,"channel_parent_correct"))
    out.update(mean_gold_probability=mean(rows,"p_gold"),mean_gold_nll=mean(rows,"nll"),
               mean_delta_gold_probability_vs_own=mean(rows,"delta_p_gold_vs_own"),
               mean_delta_gold_nll_vs_own=mean(rows,"delta_nll_vs_own"))
    return out


def aggregate(rows,seeds):
    cells=defaultdict(list)
    for r in rows:
        donor_buckets=["all"]
        if r["condition"]=="same_depth_donor":
            donor_buckets+=["predicted_same" if r["donor_pred_equals_receiver"] else "predicted_different",
                            "true_same" if r["donor_true_equals_receiver"] else "true_different"]
        for s in (str(r["seed"]),"pooled_runs"):
            for g in groups(r["depth"]):
                for donor in donor_buckets:
                    cells[r["arm"],s,r["condition"],g,donor].append(r)
    data=[]
    blank={k:(0 if isinstance(v,int) else None) for k,v in totals(rows[:1]).items()}
    for arm in ARMS:
        for s in [*map(str,seeds),"pooled_runs"]:
            for c in COND:
                for g in ("all","depth_1","depth_2","depth_4","depth_8","depth_gt_1"):
                    for d in (("all","predicted_same","predicted_different","true_same","true_different")
                              if c=="same_depth_donor" else ("all",)):
                        sub=cells.get((arm,s,c,g,d),[])
                        summary=totals(sub) if sub else blank
                        data.append(dict(arm=arm,seed=s,condition=c,depth_group=g,donor_group=d,**summary))
    return data


def comparisons(rows,meta,cfg):
    seeds=cfg["common_design"]["seed"]
    ids=list(meta)
    depths=np.array([meta[k]["depth"] for k in ids])
    by={(r["arm"],r["condition"],r["qid"],r["seed"]):r for r in rows}
    outcome={"answer_correct":"correct","gold_probability":"p_gold","gold_nll":"nll",
             "parent_correct":"channel_parent_correct"}
    bank={}
    for arm in ARMS:
        for c in COND:
            for name,key in outcome.items():
                if name=="parent_correct" and c=="mask":
                    continue
                matrix=np.array([[by[arm,c,q,s][key] for s in seeds] for q in ids],dtype=np.float64)
                bank[arm,c,name]=matrix
    for name,key in (("answer_correct","native_correct"),("gold_probability","native_p_gold"),("gold_nll","native_nll")):
        bank["native","own",name]=np.array([[by["answer","own",q,s][key] for s in seeds] for q in ids],dtype=np.float64)
    req=[(a,"own",b,"own","arm") for a,b in PAIRS]
    req += [(a,c,a,"own","intervention") for a in ARMS for c in COND if c!="own"]
    result=[]
    own_counts={}
    reps=cfg["uncertainty"]["replicates"]
    for grp in ("all","depth_1","depth_2","depth_4","depth_8","depth_gt_1"):
        chosen=np.arange(len(ids)) if grp=="all" else np.where(depths>1 if grp=="depth_gt_1" else depths==int(grp[-1]))[0]
        d=depths[chosen]; n=len(chosen)
        rng=np.random.default_rng(cfg["uncertainty"]["seed"])
        # Every resampled base contributes the mean over all fixed seeds exactly once.
        draw=np.column_stack([rng.choice(np.flatnonzero(d==v),(reps,int((d==v).sum())),replace=True)
                              for v in sorted(set(d))])
        for a,ac,b,bc,kind in req:
            for metric in outcome:
                left=bank.get((a,ac,metric));right=bank.get((b,bc,metric))
                base=dict(comparison=kind,left=a,left_condition=ac,right=b,right_condition=bc,
                          metric=metric,depth_group=grp,n_programs=n,n_seeds=len(seeds))
                if left is None or right is None:
                    result.append(dict(**base,left_mean=None,right_mean=None,difference=None,
                                       ci_low=None,ci_high=None,n_paired_programs=0))
                    continue
                u=left[chosen];v=right[chosen]
                per=(u-v).mean(axis=1)
                lo,hi=np.quantile(per[draw].mean(1),[.025,.975])
                result.append(dict(**base,left_mean=float(u.mean()),right_mean=float(v.mean()),
                                   difference=float(per.mean()),ci_low=float(lo),ci_high=float(hi),n_paired_programs=n))
                if kind=="arm" and metric=="answer_correct":
                    own_counts[a,b,grp]={"left":u.sum(0).astype(int).tolist(),"right":v.sum(0).astype(int).tolist(),"n":n}
    return result,own_counts


def gate(cfg,counts):
    conf=cfg["development_gate"]
    seeds=cfg["common_design"]["seed"]
    facts=[]
    for rival,group in (("native","all"),("answer","all"),("fixed","all"),("answer","depth_gt_1")):
        c=counts["parent",rival,group]
        diff=np.array(c["left"])-np.array(c["right"])
        delta_pp=100*int(diff.sum())/(len(seeds)*c["n"])
        if rival=="native":
            passed=delta_pp>=conf["minimum_parent_minus_native_pp"]
            rule=f"mean paired difference >= {conf['minimum_parent_minus_native_pp']} pp"
        elif group=="all":
            passed=diff.sum()>0 and (diff>0).sum()>=2
            rule="strictly positive mean difference and at least two seeds strictly ahead"
        else:
            passed=diff.sum()>0
            rule="strictly positive mean difference"
        facts.append(dict(comparison="parent-"+rival,group=group,rule=rule,**c,
                          difference_in_correct_counts_by_seed=diff.tolist(),delta_pp=delta_pp,
                          seeds_strictly_ahead=int((diff>0).sum()),passed=bool(passed)))
    ok=all(f["passed"] for f in facts)
    return dict(stage="dev",seed_order=seeds,config_sha256=sha(CONFIG),conditions=facts,
                passed=ok,decision="eligible_for_new_confirmation" if ok else "stop_at_development",
                interpretation="Predefined progression rule; bootstrap intervals do not enter the gate.")


def main():
    cfg=json.loads(CONFIG.read_bytes())
    hashes={str(CONFIG.relative_to(ROOT)):sha(CONFIG)}
    rows,pub=long_records(cfg,hashes)
    seeds=cfg["common_design"]["seed"]
    assert len(rows)==len(pub)*len(seeds)*len(ARMS)*len(COND)
    combined=aggregate(rows,seeds)
    pairs,counts=comparisons(rows,pub,cfg)
    for cell in combined:
        for baseline in ("own","native"):
            assert sum(cell[f"{baseline}_{suffix}"] for suffix in
                       ("both_correct","both_wrong","wrong_to_correct","correct_to_wrong"))==cell["n_seed_programs"]
        for parent in ("own_parent","channel_parent"):
            assert sum(cell[f"{parent}_correct_{pc}_answer_{ac}"] for pc in (0,1) for ac in (0,1))==cell[f"{parent}_n"]
    target=DATA/"analysis"
    target.mkdir(parents=True,exist_ok=True)
    scored=target/"scored_dev.jsonl"
    with scored.open("w",encoding="utf8",newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    save_csv(target/"summary.csv",combined)
    save_csv(target/"paired_ci.csv",pairs)
    save_json(target/"development_gate.json",gate(cfg,counts))
    out_files=("scored_dev.jsonl","summary.csv","paired_ci.csv","development_gate.json")
    save_json(target/"audit.json",dict(dev_programs=len(pub),long_rows=len(rows),seed_order=seeds,
        bootstrap=cfg["uncertainty"],input_hashes=hashes,script_sha256=sha(Path(__file__)),
        output_sha256={f:sha(target/f) for f in out_files},scoring_gold_used_in_predictions=False,
        validation=["exact dev qid coverage for all nine checkpoints and export manifest hashes","paired historical native dev logits and stable IDs",
                    "training-completion checkpoint hashes and frozen config", "all five score vectors reconstructed from direct logits and frozen channel coefficients",
                    "identity reproduces own logits","uniform mask has no decoded digit",
                    "donor matches same-checkpoint preassigned program distribution",
                    "shift circularly relabels full probability vector","prediction matches raw logit argmax",
                    "native/own transitions and parent/answer contingency counts sum to valid denominators in every summary cell"],
        units="pooled_runs is descriptive across seeds; paired interval sample size is base-program count. NLL is in nats."))
    print(json.dumps(gate(cfg,counts),ensure_ascii=False))


if __name__=="__main__":
    main()
