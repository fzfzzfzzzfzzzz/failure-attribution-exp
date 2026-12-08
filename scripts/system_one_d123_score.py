"""Paired, multiple-seed scoring with one statistical unit per original question."""
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from kev_menu_paired_prepare import freeze_rows, read_rows
from system_one_recovery_score import write_csv
from system_one_d123_data import OUT,checksum

SPLITS=("dev","confirm","ood","real_confirm","who_regression","variants_dev","variants_confirm")
SEEDS=(101,211,307)
ARMS=("M1","M2","M3","M4","M5")


def rowkey(q):
    return q["dataset"],q["qid"]


def avg(xs):
    return float(np.mean(xs))


def fraction(n,d):
    return n/d if d else None


@lru_cache(maxsize=40)
def bootstrap_weights(strata):
    rng=np.random.default_rng(20261202)
    w=np.zeros((3000,len(strata)),dtype=np.float32)
    for v in sorted(set(strata)):
        ix=np.array([i for i,x in enumerate(strata) if x==v])
        w[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=len(w))
    return w/len(strata)


def paired_interval(values,strata):
    a=bootstrap_weights(tuple(strata)) @ np.asarray(values,dtype=np.float32)
    return [float(z) for z in np.quantile(a,[.025,.975])]


def metrics(rows):
    n=len(rows);k=sum(r["native_ok"] for r in rows);ok=sum(r["ok"] for r in rows)
    fixed=sum(r["ok"] and not r["native_ok"] for r in rows)
    harmed=sum(not r["ok"] and r["native_ok"] for r in rows)
    recover=[r for r in rows if r["ref_ok"] and not r["native_ok"]]
    state=[r for r in rows if r["true_states"][0] is not None and r["predicted_states"][0] is not None]
    matched=[sum(r["true_states"][j]==r["predicted_states"][j] for r in state) for j in range(3)]
    joint=[r for r in state if r["true_states"]==r["predicted_states"]]
    assert ok-k==fixed-harmed
    return dict(n=n,correct=ok,accuracy=ok/n,invalid=sum(r["prediction"] is None for r in rows),
        source_errors=0,native_correct=k,w2c=fixed,w2c_n=n-k,w2c_rate=fraction(fixed,n-k),c2w=harmed,
        c2w_n=k,c2w_rate=fraction(harmed,k),net=(ok-k)/n,rr=sum(r["ok"] for r in recover),
        rr_n=len(recover),rr_rate=fraction(sum(r["ok"] for r in recover),len(recover)),
        reference_coverage=sum(r["has_ref"] for r in rows),state_n=len(state),state_early=matched[0],
        state_middle=matched[1],state_late=matched[2],state_joint=len(joint),answers_correct_given_joint=sum(r["ok"] for r in joint),
        answers_correct_other_states=sum(r["ok"] for r in state)-sum(r["ok"] for r in joint))


def main():
    dest=OUT/"analysis";dest.mkdir(exist_ok=True)
    public={s:{rowkey(q):q for q in read_rows(OUT/f"{s}.jsonl")} for s in SPLITS}
    keys={s:{rowkey(q):q for q in read_rows(OUT/"labels"/f"{s}.jsonl")} for s in SPLITS}
    refs={rowkey(r):r for r in read_rows(OUT/"reference/predictions.jsonl")}
    assert set(refs)==set(map(rowkey,read_rows(OUT/"reference_public.jsonl")))
    outputs=[];grouped={};hashes={};by_seed=[];states_rel=[]
    for split in SPLITS:
        native_rows=[r for p in sorted((OUT/"cache_index"/split).glob("rows_*.jsonl")) for r in read_rows(p)]
        native={rowkey(r):r for r in native_rows}
        assert len(native)==len(native_rows)==len(public[split])
        observed=set()
        for folder in ("train","train_k4"):
            files=sorted((OUT/folder/"predictions"/split).glob("*.jsonl"))
            for path in files:
                raw=read_rows(path)
                arm=raw[0]["method"];stage=raw[0]["training"];seed=raw[0]["seed"]
                if (arm,stage,seed) in observed and arm=="M0":
                    continue
                assert (arm,stage,seed) not in observed
                observed.add((arm,stage,seed))
                hashes[path.relative_to(OUT).as_posix()]=checksum(path)
                assert len(raw)==len(public[split]) and {rowkey(r) for r in raw}==set(native)
                samples=[]
                for r in sorted(raw,key=rowkey):
                    k=rowkey(r);q=public[split][k];l=keys[split][k];n=native[k]
                    assert r["order"]==n["order"]==[c["id"] for c in q["candidates"]]
                    assert np.array_equal(r["native_logits"],n["native_logits"])
                    assert r["native_prediction"]==n["prediction"] and all(math.isfinite(x) for x in r["logits"])
                    assert r["prediction"]==r["order"][int(np.argmax(r["logits"]))] and r["backbone_calls"]==1
                    assert r["base_id"]==q["base_id"] and r["variant"]==q["variant"]
                    ref=refs.get(k)
                    row=dict(part=split,dataset=k[0],qid=k[1],base_id=q["base_id"],variant=q["variant"],
                        stage=stage,method=arm,seed=seed,depth=q.get("depth"),tokens=r["tokens"],
                        nchoices=len(r["order"]),gold=l["gold"],native_prediction=n["prediction"],
                        prediction=r["prediction"],native_ok=n["prediction"] in l["gold"],ok=r["prediction"] in l["gold"],
                        true_states=l["state_values"],predicted_states=r["state_prediction"] or [None]*3,state_head_supervised=r["state_head_supervised"],
                        has_ref=ref is not None,ref_id=ref["prediction"] if ref else None,
                        ref_ok=ref["prediction"] in l["gold"] if ref else None)
                    samples.append(row)
                grouped[split,stage,arm,seed]={rowkey(r):r for r in samples}
                outputs.extend(samples)
                breakdown=defaultdict(list)
                for r in samples:
                    for label,value in [("all","all"),("depth",r["depth"]),("options",r["nchoices"]),
                            ("input_tokens", "1-127" if r["tokens"]<128 else "128-255" if r["tokens"]<256 else "256+"),
                            ("variant",r["variant"] if "variants_" in split else None)]:
                        if value is not None:
                            breakdown[r["dataset"],label,value].append(r)
                for (ds,axis,value),rs in breakdown.items():
                    by_seed.append(dict(part=split,dataset=ds,stage=stage,method=arm,seed=seed,axis=axis,value=value,**metrics(rs)))
                if raw[0]["state_head_supervised"] and split in ("confirm","ood"):
                    for j,idx in enumerate((1,4,7)):
                        for relation in (True,False):
                            rs=[r for r in samples if keys[split][rowkey(r)]["ancestor_of_final"][j]==relation]
                            states_rel.append(dict(part=split,stage=stage,method=arm,seed=seed,op=idx,ancestor=relation,n=len(rs),
                                exact=sum(r["predicted_states"][j]==r["true_states"][j] for r in rs)))
        assert all((a,"synth",s) in observed for a in ARMS for s in SEEDS),(split,observed)
        assert all((a,"adapt",s) in observed for a in ARMS for s in SEEDS),(split,observed)
        assert all((a,"synth",s) in observed for a in ("M3k4","M4k4") for s in SEEDS),(split,observed)
        assert ("M0","synth",0) in observed
    freeze_rows(dest/"scored.jsonl",outputs)
    write_csv(dest/"metrics_by_seed.csv",by_seed)
    write_csv(dest/"state_by_ancestry.csv",states_rel)
    table=[];contrasts=[];robust=[]
    for split in SPLITS:
        for ds in sorted({k[0] for k in public[split]}):
            ks=sorted(k for k in public[split] if k[0]==ds)
            for stage in ("synth","adapt"):
                names=list(ARMS)+(list(("M3k4","M4k4")) if stage=="synth" else [])
                m0=grouped[split,"synth","M0",0]
                matrices={"M0":np.array([[int(m0[k]["ok"]) for k in ks]]*3)}
                valid=[k for k in ks if m0[k]["has_ref"]]
                recovery=[k for k in valid if m0[k]["ref_ok"] and not m0[k]["native_ok"]]
                for arm in ["M0",*names]:
                    groups=[m0]*3 if arm=="M0" else [grouped[split,stage,arm,s] for s in SEEDS]
                    mx=np.array([[int(g[k]["ok"]) for k in ks] for g in groups]);matrices[arm]=mx
                    delta=mx-matrices["M0"]
                    # Aggregate related interventions to one mean per base question before drawing intervals.
                    bases=defaultdict(list)
                    for i,k in enumerate(ks):
                        bases[m0[k]["base_id"]].append(i)
                    strata=[str(m0[ks[ix[0]]]["depth"]) for ix in bases.values()]
                    effects=[float(delta[:,ix].mean()) for ix in bases.values()]
                    lo,hi=paired_interval(effects,strata)
                    fixed=(delta==1).sum(axis=1);harmed=(delta==-1).sum(axis=1)
                    hits=[sum(g[k]["ok"] for k in recovery) for g in groups]
                    n=len(ks); native_n=int(matrices["M0"][0].sum())
                    table.append(dict(part=split,dataset=ds,stage=stage,method=arm,n=n,base_groups=len(bases),
                        seed101_correct=int(mx[0].sum()),seed211_correct=int(mx[1].sum()),seed307_correct=int(mx[2].sum()),
                        mean_correct=avg(mx.sum(axis=1)),accuracy=mx.mean(),mean_w2c=avg(fixed),w2c_n=n-native_n,
                        mean_c2w=avg(harmed),c2w_n=native_n,mean_rr=avg(hits),rr_n=len(recovery),rr_coverage=len(valid),
                        net=avg(effects),ci025=lo,ci975=hi))
                    if split.startswith("variants_"):
                        part=split.removeprefix("variants_")
                        for kind in ("rename","permute","drop"):
                            pairs=[(k,(ds,m0[k]["base_id"])) for k in ks if m0[k]["variant"]==kind]
                            for i,g in enumerate(groups[:1] if arm=="M0" else groups):
                                seed=0 if arm=="M0" else SEEDS[i]
                                base=grouped[part,"synth" if arm=="M0" else stage,arm,seed]
                                robust.append(dict(part=split,stage=stage,method=arm,seed=seed,variant=kind,n=len(pairs),
                                    stable=sum(g[k]["prediction"]==base[b]["prediction"] for k,b in pairs),
                                    correct=sum(g[k]["ok"] for k,b in pairs),original_correct=sum(base[b]["ok"] for k,b in pairs),
                                    w2c=sum(g[k]["ok"] and not base[b]["ok"] for k,b in pairs),
                                    c2w=sum(not g[k]["ok"] and base[b]["ok"] for k,b in pairs)))
                comps={"D2_K1":{"M2":1,"M1":-1},"D2_K2":{"M4":1,"M3":-1},
                    "D3_answer":{"M3":1,"M1":-1},"D3_aux":{"M4":1,"M2":-1},
                    "interaction":{"M4":1,"M2":-1,"M3":-1,"M1":1},"shared_vs_untied":{"M4":1,"M5":-1}}
                if stage=="synth":
                    comps.update(D2_K4={"M4k4":1,"M3k4":-1},K4_vs_K2_aux={"M4k4":1,"M4":-1})
                for name,coeff in comps.items():
                    d=sum(v*matrices[n] for n,v in coeff.items())
                    effects=[float(d[:,ix].mean()) for ix in bases.values()]
                    lo,hi=paired_interval(effects,strata)
                    contrasts.append(dict(part=split,dataset=ds,stage=stage,contrast=name,n=len(ks),
                        delta=avg(effects),ci025=lo,ci975=hi,seed101=d[0].mean(),seed211=d[1].mean(),seed307=d[2].mean()))
    write_csv(dest/"seed_means.csv",table);write_csv(dest/"factorial.csv",contrasts);write_csv(dest/"robustness.csv",robust)
    freeze_rows(dest/"verification.json",[dict(split_rows={s:len(public[s]) for s in SPLITS},
        rows=len(outputs),analysis_script=checksum(__file__),reference=checksum(OUT/"reference/predictions.jsonl"),
        raw_hashes=hashes,interpretation="three independent training seeds averaged per base ID; no ensemble at inference. "
        "State metrics of arms with lambda=0 describe an unsupervised auxiliary head. CIs condition on these training seeds.")])


if __name__=="__main__":
    main()
