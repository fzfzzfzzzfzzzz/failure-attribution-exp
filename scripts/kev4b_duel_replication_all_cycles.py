"""Opponent-set sensitivity of an unchanged original-ring-trained five-way correction."""
import argparse
import json
import numpy as np
from scipy.special import expit, log_softmax, softmax
from scipy.stats import rankdata

from kev4b_complement_cycles import TEMPLATES, cycle_edges
from kev4b_complement_model import gap, read_ring
from kev4b_duel_replication_score import OUT, OLD, PARTS, SCORING, SOURCE, boot_weights, interval
from kev4b_signal_challenge import json_bytes
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha
from pathlib import Path


DEST=OUT/"all_cycles"
ORIGINAL_TEMPLATE=(0,1,2,3,4)
COMPLEMENT_TEMPLATE=(0,2,4,1,3)
PROJECTED=("expected_A","wins_A")


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    frozen(DEST/"plan.json",json_bytes({
        "script_sha256":sha(Path(__file__)), "old_fitted_sha256":sha(OLD),
        "natural_inputs_sha256":sha(SOURCE/"natural_inputs.jsonl"),"matched_inputs_sha256":sha(SOURCE/"matched_inputs.jsonl"),
        "random_order":"The order of first endpoints on the five A edges is the pre-existing question hash permutation. Enumerate all 12 unoriented, nonrotationally duplicated cycles as templates in this order, selected independently of labels. Templates overlap edges.",
        "templates":TEMPLATES,"original_index":TEMPLATES.index(ORIGINAL_TEMPLATE),"complement_index":TEMPLATES.index(COMPLEMENT_TEMPLATE),
        "prediction":"Reuse ONLY original AQuA expected_A and wins_A coefficients and scales. For each template recompute two-opponent measured strict wins and mean prior head-to-head strength from the original five-way logits. No model fitting or calibration.",
        "estimand":"For each question take 12 differences of top-one correctness (and NLL/Brier) for wins vs expected then average these within item. Bootstrap 10,000 independent questions by natural panel or whole five-item groups stratified by matched family and panel. This is the expected incremental effect of a uniformly chosen opponent template; not an ensemble choosing from 12 simultaneous decisions.",
        "secondary":"Report all template net rescues and harms and differences, count templates improving/tying/worsening; 95 and 97.5% pointwise intervals. Dependent templates are not 12 independent replications.",
        "audit":"Both special templates must match previously frozen primary-output probability vectors: A vs wins_A/expected_A, complementary B vs transfer_wins_B/transfer_expected_B. New probabilities are frozen for both cohorts before this analysis joins either key."
    }))


def distributions(q,params):
    ids=q["pool"];assert ids==list("ABCDE")
    z=np.asarray(q["original"]["logits"]);p=log_softmax(z)
    order=[ids.index(v["order"][0]) for v in q["pairs_a"][::2]]
    assert len(set(order))==5
    edges=read_ring(q["pairs_a"],ids)|read_ring(q["pairs_b"],ids)
    base=np.stack((p,rankdata(-z),gap(z)),axis=1)
    wins_by_cycle=[]; expected_by_cycle=[]
    for template in TEMPLATES:
        wins=np.zeros(5); expected=np.zeros(5)
        for x,y in cycle_edges(template):
            a,b=sorted((order[x],order[y]))
            v=edges[a,b]
            wins[a]+=min(v)>0; wins[b]+=max(v)<0
            expected[a]+=expit(z[a]-z[b]);expected[b]+=expit(z[b]-z[a])
        f=np.column_stack((base,expected/2,wins/2))
        f-=f.mean(axis=0)
        for method,target in (("wins_A",wins_by_cycle),("expected_A",expected_by_cycle)):
            par=params[method];n=len(par["scale"])
            target.append(softmax((f[:,:n]/par["scale"])@par["w"]).tolist())
    return {"expected":expected_by_cycle,"wins":wins_by_cycle}


def predict(part):
    params=json.loads(OLD.read_bytes())["params"]["AQuA-RAT"]
    raw=read(OUT/f"{part}_bundles.jsonl")
    qs=[{k:q[k] for k in ("dataset","qid","group","split","source_split")} | distributions(q,params) for q in raw]
    main={rowkey(q):q for q in read(SCORING/f"{part}_blind.jsonl")}
    assert len(main)==len(qs)
    err=0.
    for q in qs:
        m=main[rowkey(q)]["probs"]
        for t,expected,wins in ((ORIGINAL_TEMPLATE,"expected_A","wins_A"),
                                (COMPLEMENT_TEMPLATE,"transfer_expected_B","transfer_wins_B")):
            i=TEMPLATES.index(t)
            for name,primary in (("expected",expected),("wins",wins)):
                d=np.max(np.abs(np.asarray(q[name][i])-m[primary]))
                assert d<1e-12 and np.argmax(q[name][i])==np.argmax(m[primary])
                err=max(err,float(d))
    out=DEST/f"{part}_blind.jsonl"
    frozen(out,dump(qs))
    frozen(DEST/f"{part}_blind_manifest.json",json_bytes(dict(n=len(qs),source=sha(OUT/f"{part}_bundles.jsonl"),
           predictions=sha(out),plan=sha(DEST/"plan.json"),primary=sha(SCORING/f"{part}_blind.jsonl"),
           max_probability_error_on_A_and_B=err)))


def panel(qs,keys,matched):
    n=len(qs); y=np.array([keys[rowkey(q)] for q in qs]); ws=boot_weights(qs,matched)
    a,b=(np.asarray([q[k] for q in qs]) for k in ("expected","wins"))
    fixed=np.arange(n)[:,None]; ix=np.arange(12);l=np.eye(5)[y][:,None,:]
    a_hit=(np.argmax(a,axis=2)==y[:,None]).astype(int)
    b_hit=(np.argmax(b,axis=2)==y[:,None]).astype(int)
    metrics={"accuracy":b_hit-a_hit,"nll":np.log(a[fixed,ix,y[:,None]])-np.log(b[fixed,ix,y[:,None]]),
             "brier":np.sum((b-l)**2-(a-l)**2,axis=2)}
    direct={k:ws@v/n for k,v in metrics.items()}
    template_rows=[]
    for j,t in enumerate(TEMPLATES):
        delta=metrics["accuracy"][:,j]
        row=dict(template=t,index=j,expected_correct=int(sum(a_hit[:,j])),wins_correct=int(sum(b_hit[:,j])),
                 rescued=int((delta>0).sum()),harmed=int((delta<0).sum()),
                 changed=int(np.sum(a.argmax(axis=2)[:,j]!=b.argmax(axis=2)[:,j])))
        row.update({k:interval(v[:,j].mean(),direct[k][:,j]) for k,v in metrics.items()})
        template_rows.append(row)
    counts={}
    for k,v in metrics.items():
        diff=v.mean(axis=0)*(1 if k=="accuracy" else -1)
        counts[k]=dict(improved=int(sum(diff>1e-14)),tie=int(sum(abs(diff)<=1e-14)),worsened=int(sum(diff< -1e-14)))
    avg={k:interval(v.mean(axis=1).mean(),direct[k].mean(axis=1)) for k,v in metrics.items()}
    return dict(n=n,templates=template_rows,counts=counts,within_question_average=avg,
                expected_mean_correct=float(a_hit.sum(axis=0).mean()),wins_mean_correct=float(b_hit.sum(axis=0).mean()))


def score(part):
    for part_name in PARTS:
        m=json.loads((DEST/f"{part_name}_blind_manifest.json").read_bytes())
        assert m["predictions"]==sha(DEST/f"{part_name}_blind.jsonl")
    qs=read(DEST/f"{part}_blind.jsonl")
    keys={rowkey(q):ord(q["gold"][0])-65 for q in read(SOURCE/f"{part}_labels.jsonl")}
    assert len(keys)==len(qs) and set(map(rowkey,qs))==set(keys)
    summary={s:panel([q for q in qs if s=="all" or q["split"]==s],keys,part=="matched") for s in ("all","confirm","reserve")}
    frozen(DEST/f"{part}_summary.json",json_bytes(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","predict","score"))
    parser.add_argument("part",choices=PARTS,nargs="?")
    cmd=parser.parse_args();freeze()
    if cmd.action=="predict":predict(cmd.part)
    if cmd.action=="score":score(cmd.part)
