"""Independently reconstruct D2/D3 accuracy, recovery and per-program factorial intervals."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def tables(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(x):
    return x["dataset"],x["qid"]


def close(a,b,tol=3e-6):
    if abs(float(a)-float(b))>tol:
        raise AssertionError((a,b))


def audit(root):
    a=root/"analysis"; nom=json.loads((root/"train/freeze.json").read_bytes())["nomination"]
    ref={key(r):r["prediction"] for r in rows(root/"reference/predictions.jsonl")}
    assert len(ref)==len(rows(root/"reference_public.jsonl")) and set(ref)==set(map(key,rows(root/"reference_public.jsonl")))
    pub={}; raw={}; gold={}
    for part in ("dev","confirm","ood","real_confirm","who_regression","variants_dev","variants_confirm"):
        pub[part]={key(r):r for r in rows(root/(part+".jsonl"))}
        gold[part]={key(r):set(r["gold"]) for r in rows(root/"labels"/(part+".jsonl"))}
        for family in ("train","train_k4"):
            for f in (root/family/"predictions"/part).glob("*.jsonl"):
                data=rows(f); sample=data[0]
                tag=(part,sample["training"],sample["method"],sample["seed"])
                raw[tag]={key(r):r["prediction"] for r in data}
                assert len(raw[tag])==len(pub[part])
    ms=tables(a/"seed_means.csv"); cs=tables(a/"factorial.csv"); rs=tables(a/"robustness.csv")
    nom_rows={}; cov={}; grouped_confirm={}
    matrices={}; bootstrap={}; units={}
    for r in ms:
        part,ds,stage,arm=[r[k] for k in ("part","dataset","stage","method")]
        group=(part,ds); kk=sorted(k for k in pub[part] if k[0]==ds)
        native=raw[part,"synth","M0",0]; known=[k for k in kk if k in ref]
        elig=[k for k in known if ref[k] in gold[part][k] and native[k] not in gold[part][k]]
        all_preds=([native]*3 if arm=="M0" else [raw[part,stage,arm,s] for s in (101,211,307)])
        correct=np.asarray([[int(v[k] in gold[part][k]) for k in kk] for v in all_preds]); matrices[part,ds,stage,arm]=correct
        k0=np.asarray([int(native[k] in gold[part][k]) for k in kk]); diff=correct-k0[None,:]
        wins=(diff==1).sum(1); harms=(diff==-1).sum(1)
        counts=correct.sum(1); hits=[sum(v[k] in gold[part][k] for k in elig) for v in all_preds]
        for i,s in enumerate((101,211,307)):
            close(r["seed"+str(s)+"_correct"],counts[i])
        close(r["n"],len(kk)); close(r["mean_correct"],counts.mean());close(r["accuracy"],correct.mean())
        close(r["rr_coverage"],len(known));close(r["mean_rr"],np.mean(hits));close(r["rr_n"],len(elig))
        close(r["w2c_n"],len(kk)-k0.sum()); close(r["mean_w2c"],wins.mean());close(r["mean_c2w"],harms.mean());close(r["c2w_n"],k0.sum())
        bases=defaultdict(list)
        for j,k in enumerate(kk):
            bases[pub[part][k]["base_id"]].append(j)
        close(r["base_groups"],len(bases))
        if group not in bootstrap:
            unit_ix=list(bases.values()); units[group]=unit_ix
            st=[str(pub[part][kk[q[0]]].get("depth")) for q in unit_ix]
            rng=np.random.default_rng(20261202); draws=np.zeros((3000,len(st)),dtype=int)
            for h in sorted(set(st)):
                i=np.flatnonzero(np.array(st)==h)
                draws[:,i]=rng.multinomial(len(i),np.repeat(1/len(i),len(i)),size=3000)
            bootstrap[group]=draws
        estimates=np.array([diff[:,idx].mean() for idx in units[group]])
        close(r["net"],estimates.mean())
        boot=bootstrap[group]@estimates/len(estimates)
        lo,hi=np.quantile(boot,[.025,.975]);close(r["ci025"],lo);close(r["ci975"],hi)
        if part in ("confirm","real_confirm") and arm==nom[stage]:
            nom_rows[(part,ds,stage)]=dict(method=arm,n=len(kk),refs=len(known),recoverable=len(elig),
                rr_hits=hits,correct=counts.tolist(),native=int(k0.sum()),fix=wins.tolist(),harm=harms.tolist())
        if part=="confirm" and stage=="synth":
            grouped_confirm[arm]=dict(accuracy=float(correct.mean()),correct=counts.tolist(),net=estimates.mean())
    coefficients={
        "D2_K1":{"M2":1,"M1":-1},"D2_K2":{"M4":1,"M3":-1},"D3_answer":{"M3":1,"M1":-1},
        "D3_aux":{"M4":1,"M2":-1},"interaction":{"M4":1,"M2":-1,"M3":-1,"M1":1},
        "shared_vs_untied":{"M4":1,"M5":-1},"D2_K4":{"M4k4":1,"M3k4":-1},"K4_vs_K2_aux":{"M4k4":1,"M4":-1}}
    contrast={}
    for r in cs:
        part,ds,stage,c=[r[k] for k in ("part","dataset","stage","contrast")]
        delta=sum(w*matrices[part,ds,stage,m] for m,w in coefficients[c].items())
        group=part,ds
        x=np.array([delta[:,ii].mean() for ii in units[group]])
        close(r["delta"],x.mean())
        for i,s in enumerate((101,211,307)):close(r["seed"+str(s)],delta[i].mean())
        ci=np.quantile(bootstrap[group]@x/len(x),[.025,.975])
        close(r["ci025"],ci[0]);close(r["ci975"],ci[1])
        if part=="confirm" and stage=="synth":
            contrast[c]=dict(delta=float(x.mean()),ci=ci.tolist())
    stability={}
    for r in rs:
        part,stage,arm,seed,variant=r["part"],r["stage"],r["method"],int(r["seed"]),r["variant"]
        which=part.replace("variants_","")
        pp=pub[part]; vmap=raw[part,stage if arm!="M0" else "synth",arm,seed]
        bmap=raw[which,stage if arm!="M0" else "synth",arm,seed]
        group=[k for k,q in pp.items() if q["variant"]==variant]
        actual=[]
        for k in group:
            b=k[0],pp[k]["base_id"]
            assert b in pub[which] and gold[part][k]==gold[which][b]
            opts=set(c["id"] for c in pp[k]["candidates"]); base_opts=set(c["id"] for c in pub[which][b]["candidates"])
            if variant=="drop":
                assert len(base_opts-opts)==1 and not (gold[part][k]&(base_opts-opts))
            else:assert opts==base_opts
            v,bp=vmap[k],bmap[b]; actual.append((v==bp,v in gold[part][k],bp in gold[part][k]))
        n=len(actual)
        close(r["n"],n);close(r["stable"],sum(z[0] for z in actual));close(r["correct"],sum(z[1] for z in actual))
        close(r["original_correct"],sum(z[2] for z in actual));close(r["w2c"],sum(z[1] and not z[2] for z in actual))
        close(r["c2w"],sum(z[2] and not z[1] for z in actual))
        stability[part]=dict(variant_rows=len(pub[part]),independent_bases=len(set(i["base_id"] for i in pub[part].values())),
                             per_variant=n,unit="base program",stratification="nominal depth")
    data=dict(analysis_hashes={n:sha(a/n) for n in ("seed_means.csv","factorial.csv","robustness.csv","scored.jsonl")},
        verified_seed_means=len(ms),verified_factorial=len(cs),verified_robustness=len(rs),nomination=nom,
        nominated_coverage=[dict(part=k[0],dataset=k[1],stage=k[2],**v) for k,v in nom_rows.items()],
        synth_confirm=grouped_confirm,synth_confirm_contrasts=contrast,variants=stability,
        interpretation="Scores use three seed-specific predictions on identical questions; no ensembling. Paired interval resamples base programs within nominal-depth strata after averaging seeds and related variants. Reference recovery is identifiable on covered items only.")
    p=root/"independent_outcome_audit.json"
    text=json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    if p.exists():assert p.read_text(encoding="utf8")==text
    else:
        with p.open("x",encoding="utf8") as f: f.write(text)
    print(json.dumps({k:v for k,v in data.items() if k in ("verified_seed_means","verified_factorial","verified_robustness","nominated_coverage","synth_confirm","synth_confirm_contrasts")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    audit(p.parse_args().root)
