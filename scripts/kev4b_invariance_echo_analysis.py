"""Score blind five-way choices when the original stem echoes every unchanged alternative."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax
from scipy.stats import rankdata

from kev4b_invariance_rank import IDS, key_table, scores
from kev4b_probability_model import L2, fit_listwise, fit_temp, gap
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


STUDY = Path(__file__).resolve().parents[1] / "results/kev4b_invariance_20261202"
OUT = STUDY / "echo_analysis"
NATURAL = ("AQuA-RAT", "CommonsenseQA")
DIRECT = {
    "original": ("original",),
    "echo_three": ("original","keylist","textlist"),
    "sham_two": ("original","keysham"),
    "sham_three": ("original","keysham","word1"),
    "word_three": ("original","word1","word2"),
    "generic_four": ("original","keysham","word1","word2"),
    "labeled_echo": ("keylist",), "unlabeled_echo": ("textlist",),
}
BASE = ("native_logp","native_rank","native_gap","sham_logp")
LEARNED = {
    "baseline": BASE,
    "add_echo": BASE + ("echo_logmean",),
    "add_response": BASE + ("echo_logmean","echo_min_logodds_shift"),
    "matched_wording": BASE + ("word_logmean","word_min_logodds_shift"),
}
CONTRASTS = [
    ("echo_three","original"),("echo_three","word_three"),("echo_three","sham_two"),
    ("echo_three","sham_three"),("labeled_echo","unlabeled_echo"),
    ("T_echo_three","T_original"),("T_echo_three","T_word_three"),("T_echo_three","T_sham_two"),
    ("T_echo_three","T_sham_three"),("add_echo","baseline"),("add_response","add_echo"),
    ("add_response","baseline"),("add_response","matched_wording"),("add_response","T_generic_four"),
    ("add_response","T_echo_three"),("add_response","original")]


def save(path,data):
    frozen(path,(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def plan():
    save(OUT/"plan.json",dict(
        code_sha256=sha(Path(__file__)), fixed_primary="echo_three", native_method_sets=DIRECT, learned_features=LEARNED,
        contrast_order=CONTRASTS, source="Replicate fixed public choice texts in the state before the unaltered native five-option menu. Keylist also repeats labels, textlist does not. Keysham repeats five generic slots. Same position, label mapping, task, and correct answers for all probes.",
        stress="Report per-view rate of changed answers with disjoint rescues, harms and both-wrong transitions. Direct transparent rule is normalized arithmetic average of native probabilities at original, keylist, textlist. Other methods are prespecified comparisons, with no model selection.",
        adjusted="Four actual queries for add_response (original, keylist, textlist, keysham). Nested baseline uses original log-p, original rank, gap to strongest other, and keysham log-p. Then add log of arithmetic mean of two echoes. Then add the smaller candidate log-odds shift between keylist or textlist vs generic keysham. Matched wording uses word1/word2 with identical transformations and four-query total. Center features within each question, scale on history, fixed listwise L2=.1. Untuned original vs echoes direct scoring; historical temperatures also shown to compare all proper scores symmetrically.",
        sample="212 historical per natural task, natural 320+320 and zero-fit ExactMath5 400 via AQuA historical calibration and weights. Freeze all 1,040 question probability vectors before joining any evaluation key. Report each wave separately.",
        inference="10,000 paired bootstrap original question units; fixed natural confirm/reserve strata and 8 exact families by two waves when combined. Intervals are nominal; template transfer beyond eight exact families is untested.",
    ))


def view_logits(row, key, extra=False):
    group = row["extra_views"] if extra else row["views"]
    v = group[key]
    if isinstance(v, dict):
        assert v.get("order", IDS) == IDS and v.get("display", IDS) == IDS
        v = v["logits"]
    arr = np.asarray(v,dtype=float)
    assert arr.shape == (5,) and np.isfinite(arr).all()
    return arr


def odds(z):
    return np.array([z[i] - logsumexp(np.delete(z,i)) for i in range(5)])


def represent(q,e):
    assert rowkey(q)==rowkey(e) and q["pool"]==IDS and e.get("pool", IDS)==IDS
    assert set(e["extra_views"])=={"keylist","textlist","keysham"}
    z = {k:view_logits(q,k) for k in ("original","word1","word2")}
    z.update({k:view_logits(e,k,True) for k in ("keylist","textlist","keysham")})
    p = {k:softmax(scores) for k,scores in z.items()}
    direct = {name:np.stack([p[v] for v in views]).mean(axis=0) for name,views in DIRECT.items()}
    feat = dict(native_logp=log_softmax(z["original"]),native_rank=rankdata(-z["original"],method="average"),
                native_gap=gap(z["original"]),sham_logp=log_softmax(z["keysham"]))
    for name,arms in (("echo",("keylist","textlist")),("word",("word1","word2"))):
        feat[name+"_logmean"]=np.log(np.mean([p[s] for s in arms],axis=0))
        feat[name+"_min_logodds_shift"]=np.minimum(odds(z[arms[0]]),odds(z[arms[1]]))-odds(z["keysham"])
    return {k:q[k] for k in ("dataset","qid","group","split")} | {"direct":direct,"features":feat,
                "view_tops":{k:int(np.argmax(v)) for k,v in z.items()}}


def examples(part):
    qs=read(STUDY/f"{part}_bundles.jsonl")
    extras=read(STUDY/f"{part}_echo_bundles.jsonl")
    by_id={rowkey(q):q for q in extras}
    assert len(qs)==len(by_id)==len(extras) and {rowkey(q) for q in qs}==set(by_id)
    return [represent(q,by_id[rowkey(q)]) for q in qs]


def design(qs, arm):
    tensor=np.stack([np.stack([q["features"][s] for s in LEARNED[arm]],axis=1) for q in qs])
    return tensor - tensor.mean(axis=1,keepdims=True)


def train():
    data = examples("old")
    keys = key_table(STUDY/"old_labels.jsonl")
    assert len(data)==len(keys)==424 and L2 == .1
    models = {}
    for ds in NATURAL:
        qs=[q for q in data if q["dataset"]==ds]
        assert len(qs)==212
        y=np.array([IDS.index(keys[rowkey(q)]) for q in qs])
        models[ds]={"temperatures":{k:fit_temp(np.stack([q["direct"][k] for q in qs]),y) for k in DIRECT},
                    "learned":{k:fit_listwise(design(qs,k),y) for k in LEARNED}}
    save(OUT/"fitted.json",models)


def forecast():
    models=json.loads((OUT/"fitted.json").read_bytes())
    data=examples("new")
    output=[]
    for ds in (*NATURAL,"ExactMath5"):
        qs=[q for q in data if q["dataset"]==ds]
        assert len(qs)==(400 if ds=="ExactMath5" else 320)
        pars=models["AQuA-RAT" if ds=="ExactMath5" else ds]
        ps={k:np.stack([q["direct"][k] for q in qs]) for k in DIRECT}
        for k in DIRECT:
            ps["T_"+k]=softmax(np.log(ps[k])/pars["temperatures"][k],axis=1)
        for k,v in pars["learned"].items():
            ps[k]=softmax((design(qs,k)/v["scale"])@v["w"],axis=1)
        output.extend({k:q[k] for k in ("dataset","qid","group","split","view_tops")} |
                      {"probs":{k:val[i].tolist() for k,val in ps.items()}} for i,q in enumerate(qs))
    frozen(OUT/"blind.jsonl",dump(output))
    save(OUT/"blind_manifest.json",dict(n=len(output),predictions_sha256=sha(OUT/"blind.jsonl"),
                  fit_sha256=sha(OUT/"fitted.json"),plan_sha256=sha(OUT/"plan.json"),
                  bundles_sha256=sha(STUDY/"new_bundles.jsonl"),echo_bundles_sha256=sha(STUDY/"new_echo_bundles.jsonl")))


def transitions(ref,new,y):
    a,b=ref==y,new==y
    return dict(rescued=int((~a&b).sum()), harmed=int((a&~b).sum()),
                both_wrong_changed=int(((~a)&(~b)&(ref!=new)).sum()), changes=int((ref!=new).sum()))


def summarize(qs,keys):
    result=scores(qs,keys)
    y=np.array([IDS.index(keys[rowkey(q)]) for q in qs])
    tops={m:np.stack([q["probs"][m] for q in qs]).argmax(axis=1) for m in result}
    strata=np.array([q["qid"].rsplit("-",1)[0] if q["dataset"]=="ExactMath5" else q["split"] for q in qs])
    rng=np.random.default_rng(202612021)
    samples=np.hstack([rng.choice(np.flatnonzero(strata==s),size=(10000,sum(strata==s))) for s in sorted(set(strata))])
    out=dict(n=len(qs), view_transitions={},methods={}, contrasts={})
    for k in qs[0]["view_tops"]:
        top=np.array([q["view_tops"][k] for q in qs])
        out["view_transitions"][k]=transitions(tops["original"],top,y) | {"correct":int(np.sum(top==y))}
    for m,arr in result.items():
        out["methods"][m]={k:float(v.mean()) for k,v in arr.items()} | {"correct":int(arr["accuracy"].sum())} | transitions(tops["original"],tops[m],y)
    for m,b in CONTRASTS:
        delta=transitions(tops[b],tops[m],y)
        for metric in ("accuracy","nll","brier"):
            dif=result[m][metric]-result[b][metric]
            delta[metric]=[float(dif.mean()),*np.quantile(dif[samples].mean(axis=1),[.025,.975]).tolist()]
        out["contrasts"][m+" minus "+b]=delta
    return out


def evaluate():
    manifest=json.loads((OUT/"blind_manifest.json").read_bytes())
    assert sha(OUT/"blind.jsonl")==manifest["predictions_sha256"]
    data=read(OUT/"blind.jsonl")
    keys=key_table(STUDY/"new_labels.jsonl")
    assert {rowkey(q) for q in data}==set(keys) and len(data)==len(keys)==1040
    out={}
    for ds in (*NATURAL,"ExactMath5"):
        qs=[q for q in data if q["dataset"]==ds]
        groups={"main":qs}
        if ds=="ExactMath5":
            groups.update({w:[q for q in qs if q["qid"].split("-")[1]==w] for w in ("one","two")})
        else:
            groups.update({s:[q for q in qs if q["split"]==s] for s in ("confirm","reserve")})
        out[ds]={s:summarize(r,keys) for s,r in groups.items()}
    save(OUT/"summary.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","fit","predict","score"))
    a=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.action=="plan":
        plan()
    else:
        assert json.loads((OUT/"plan.json").read_bytes())["code_sha256"]==sha(Path(__file__))
        {"fit":train,"predict":forecast,"score":evaluate}[a.action]()
