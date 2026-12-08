"""Freeze the standalone old two-stage model's blind predictions from the first new wave."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from choice_response_collect import probes
import kev4b_signal_analysis as signal
from kev4b_signal_collect import digest, reject_labels

ROOT=Path(__file__).resolve().parents[1]
SEARCH=ROOT/"results/kev4b_signal_search_20261201"
WAVE=SEARCH/"new_wave1"
FROZEN=signal.DEST/"frozen.json"
DEST=signal.DEST/"new_wave1"
sha=signal.common.digest


def read(path):
    return signal.common.lines(path)


def freeze_bytes(path, raw):
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f"Conflicting existing blind freeze {path}")
        return
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def encode(obj):
    return (json.dumps(signal.common.clean(obj),ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()


def key(q):
    return q["dataset"],q["qid"]


def create_predictions(wave, freeze, out):
    """Only blind inputs/collector outputs and the prior fit are accepted here."""
    finished=json.loads((wave/"complete.json").read_text(encoding="utf-8-sig"))
    identity=json.loads((wave/"identity.json").read_text(encoding="utf-8-sig"))
    for field,path in (("inputs_sha256",wave/"inputs.jsonl"),("manifest_sha256",wave/"probe_manifest.jsonl")):
        if sha(path)!=identity[field]:
            raise ValueError(f"Mismatched collection identity for {path}")
    if (sha(wave/"responses.jsonl")!=finished["responses_sha256"] or digest(identity)!=finished["run_id"]
            or identity["model"]!="native" or identity["dtype"]!="bf16"):
        raise ValueError("not the verified complete native BF16 wave")
    model=json.loads(freeze.read_text(encoding="utf-8-sig"))
    if model["source_sha256"]!=sha(signal.__file__):
        raise ValueError("frozen readout implementation changed")
    ins=read(wave/"inputs.jsonl")
    points=read(wave/"responses.jsonl")
    plans=read(wave/"probe_manifest.jsonl")
    inputs={key(q):q for q in ins}
    if finished["questions"]!=len(ins) or len(inputs)!=len(ins) or finished["menus"]!=len(points):
        raise ValueError("wrong question/response count")
    expected={(key(q),p["probe_id"]):p["order"] for q in plans for p in q["probes"]}
    measured=defaultdict(dict)
    seen=set()
    for r in points:
        reject_labels(r)
        k=key(r); index=(k,r["probe_id"])
        if (index in seen or expected[index]!=r["order"] or finished["run_id"]!=r["run_id"] or
                r["evidence_sha256"]!=hashlib.sha256(inputs[k]["evidence"].encode()).hexdigest() or r["status"]!="ok"):
            raise ValueError(f"invalid measurement {index}")
        seen.add(index)
        order=tuple(r["order"])
        if order in measured[k]:
            raise ValueError(f"duplicate ordered menu in {k}")
        measured[k][order]=r
    if seen!=set(expected) or inputs.keys()!=measured.keys():
        raise ValueError("incomplete planned wave")
    splits=Counter(); groups=set(); pred=[]
    for q in ins:
        reject_labels(q)
        ds,qid=key(q)
        group=q["group"];split=q["split"]
        if ((ds,group) in groups or group in model["original_groups"][ds] or qid in model["original_qids"][ds]):
            raise ValueError("overlap in evaluation cohorts or with old development groups")
        groups.add((ds,group));splits[ds,split]+=1
        pool=[c["id"] for c in q["candidates"]]
        p=probes(pool)
        if (len(pool),p["base_full"],len(p["full"]),len(p["deleted"]))!=(5,6,11,5):
            raise ValueError("not the frozen five-candidate probe schedule")
        lookup=measured[ds,qid]
        bundle=dict(dataset=ds,qid=qid,group=group,pool=pool,base_full=p["base_full"],
                    full=[lookup[tuple(o)] for o in p["full"]],
                    deleted=[dict(lookup[tuple(d["order"])],parent=d["parent"]) for d in p["deleted"]])
        row=signal.export(signal.features(bundle),model["models"][ds],None)
        row["split"]=split
        pred.append(row)
    expected_splits={(ds,sp):n for ds in ("AQuA-RAT","CommonsenseQA") for sp,n in (("confirm",64),("reserve",32))}
    if dict(splits)!=expected_splits:
        raise ValueError(f"unexpected split {splits}")
    out.mkdir(parents=True,exist_ok=True)
    target=out/"blind_predictions.jsonl"
    freeze_bytes(target,b"".join(encode(r) for r in pred))
    audit=dict(frozen_model_sha256=sha(freeze),implementation_sha256=sha(signal.__file__),
               runner_sha256=sha(__file__),complete=finished,
               inputs_sha256=identity["inputs_sha256"],menu_manifest_sha256=identity["manifest_sha256"],
               predictions_sha256=sha(target),rows=len(pred),
               split_counts={ds:{s:splits[ds,s] for s in ("confirm","reserve")} for ds in sorted({k[0] for k in splits})})
    freeze_bytes(out/"blind_freeze.json",encode(audit))
    print("Blind predictions frozen",len(pred),audit["predictions_sha256"])


def opportunities(rows, labels, path):
    by=defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    result=[]
    for ds,qs in by.items():
        for mode in ("M","D"):
            cells=defaultdict(Counter)
            error,signal_values=[],[]
            for q in qs:
                audit=q["audit"][mode]
                y=labels[key(q)]
                wrong=y!=q["A"]
                loss=audit["lost"];present=audit["present"]
                raw=q["results"]["raw"]["challenger_p"]
                runnerup=q["challengers"][signal.tiesafe_top(q["challengers"],raw)]
                winners=audit["challenger_wins"]
                top=[c for c,v in winners.items() if v==max(winners.values())]
                if present:
                    error.append(wrong);signal_values.append(loss/present)
                if loss==0:
                    status="no_loss"
                elif loss==1:
                    status="one_loss"
                else:
                    status="two_or_more_unique" if len(top)==1 else "two_or_more_tied"
                for cell in ("all",status):
                    c=cells[cell]
                    c["n"]+=1;c["original_errors"]+=int(wrong)
                    c["losses"]+=loss;c["A_present"]+=present
                    c["unique_challenger"]+=int(len(top)==1)
                    if wrong and len(top)==1:
                        c["wrong_with_unique"]+=1
                        c["unique_correct_on_wrong"]+=int(top[0]==y)
                        c["runnerup_correct_same_wrong"]+=int(runnerup==y)
            fields=("n","original_errors","losses","A_present","unique_challenger","wrong_with_unique",
                    "unique_correct_on_wrong","runnerup_correct_same_wrong")
            for cell in ("all","no_loss","one_loss","two_or_more_unique","two_or_more_tied"):
                c=cells[cell]
                result.append(dict(dataset=ds,mode=mode,opportunity=cell,**{k:c[k] for k in fields},
                                   raw_loss_fraction_risk_auc=(signal.auc(signal_values,error) if cell=="all" else None)))
    signal.common.table(path,result)


def score_predictions(out, label_path):
    witness=json.loads((out/"blind_freeze.json").read_text(encoding="utf8"))
    predfile=out/"blind_predictions.jsonl"
    if sha(predfile)!=witness["predictions_sha256"] or sha(__file__)!=witness["runner_sha256"]:
        raise ValueError("blind predictions or evaluator changed")
    preds=read(predfile)
    if len(preds)!=witness["rows"]:
        raise ValueError("incomplete freeze")
    # Label access first occurs here, after prediction-integrity verification.
    labels=signal.gold_table(label_path)
    if set(labels)!={key(q) for q in preds}:
        raise ValueError("new labels and frozen blind predictions have different IDs")
    for scope in ("confirm","reserve","combined"):
        rows=[r for r in preds if scope=="combined" or scope==r["split"]]
        target=out/scope
        signal.evaluate(rows,labels,target)
        opportunities(rows,labels,target/"opportunities.csv")
    signal.common.write_json(out/"evaluation.json",dict(predictions_sha256=sha(predfile),labels_sha256=sha(label_path),
                freeze_sha256=sha(out/"blind_freeze.json"),subsets=["confirm","reserve","combined"]))
    print("Scored confirm, reserve, and combined groups",len(preds))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    f=commands.add_parser("freeze")
    f.add_argument("--wave",type=Path,default=WAVE)
    f.add_argument("--frozen",type=Path,default=FROZEN)
    f.add_argument("--out",type=Path,default=DEST)
    s=commands.add_parser("evaluate")
    s.add_argument("--out",type=Path,default=DEST)
    s.add_argument("--labels",type=Path,default=SEARCH/"labels.jsonl")
    cfg=parser.parse_args()
    if cfg.action=="freeze":
        create_predictions(cfg.wave,cfg.frozen,cfg.out)
    else:
        score_predictions(cfg.out,cfg.labels)
