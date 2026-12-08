"""Freeze fresh real questions by public content, before accessing their scoring keys."""
from collections import Counter
import json
import subprocess
import tempfile
from pathlib import Path

from kev4b_aqua_depth_data import issue
from kev4b_csqa_duels_data import LexicalIndex, menu_issue
from kev4b_invariance_replication_data import number_template
from kev4b_probability_data import training_rows
from kev4b_signal_newdata import words
from kev_deletion_dev_sample import aqua_rows
from system_one_d123_data import OUT,OLD,ROOT,checksum,h,freeze_rows,read_rows,save_part
from system_one_panel import choice_row,complete_state,INSTRUCTIONS


def archival_hits(ids):
    rg=["rg","--no-ignore","--hidden","--no-filename","--no-heading","--no-line-number","-o","-F"]
    for glob in ("*.json","*.jsonl","*.csv","*.tsv","!results/"+OUT.name+"/**",
                 "!data/processed/kev_mcq_deletion/validation_eligible.jsonl"):
        rg+=["-g",glob]
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/"ids.txt"
        path.write_text("\n".join(ids)+"\n",encoding="ascii")
        result=subprocess.run([*rg,"-f",str(path),"results","research","reports","paper","data","build"],
                              cwd=ROOT,capture_output=True)
    if result.returncode not in (0,1):
        raise RuntimeError(result.stderr.decode(errors="replace")[-600:])
    return set(result.stdout.decode("ascii").splitlines())


def prior_stems():
    stems=set()
    paths=list((ROOT/"results").rglob("*inputs*.jsonl"))+[OLD/f"{s}.jsonl" for s in ("train","confirmation","panel")]
    for p in paths:
        if OUT in p.parents:
            continue
        with p.open(encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                r=json.loads(line)
                if r.get("dataset") in ("AQuA-RAT","CommonsenseQA"):
                    s=r.get("evidence") or r.get("state") or r.get("question")
                    if isinstance(s,str):
                        stems.add(s)
    cache=ROOT/".cache/kev_mcq_sources"
    for name in ("aqua_dev_26b64ed.jsonl","aqua_test_26b64ed.jsonl"):
        stems.update(r["question"] for r in aqua_rows(cache/name))
    stems.update(r["question"]["stem"] for r in read_rows(cache/"commonsenseqa.jsonl"))
    return stems


def real():
    stems=prior_stems()
    ix,templates=LexicalIndex(),LexicalIndex()
    for s in sorted(stems):
        ix.add(words(s));templates.add(number_template(s))
    aqua,ameta=training_rows()
    csfile=ROOT/".cache/kev_mcq_sources/commonsenseqa_official_train.jsonl"
    assert checksum(csfile)=="58ffa3c8472410e24b8c43f423d89c8a003d8284698a6ed7874355dedd09a2fb"
    cs=read_rows(csfile)
    sets={"real_train":[],"real_confirm":[]}
    excluded=Counter()
    for ds,src in (("AQuA-RAT",aqua),("CommonsenseQA",cs)):
        candidates=sorted(src,key=lambda z:h("fresh-real",ds,z["id"]))[:600]
        hits=archival_hits([r["id"].removesuffix("_1") for r in candidates])
        kept=0
        for raw in candidates:
            k=raw["id"]
            if k.removesuffix("_1") in hits:
                excluded[ds+" archive ID"]+=1;continue
            if ds=="AQuA-RAT":
                text,opts,err=raw["question"],raw["choices"],issue(raw)
            else:
                q=raw["question"]
                text,opts,err=q["stem"],q["choices"],menu_issue(q)
            if err or ix.reason(words(text)) or templates.reason(number_template(text)):
                excluded[ds+" eligibility or near-duplicate"]+=1;continue
            ix.add(words(text));templates.add(number_template(text))
            c=[dict(id=o["label"],text=o["text"]) for o in opts]
            split="real_train" if kept<96 else "real_confirm"
            row=choice_row(ds,k,text,c,k,"official_train")
            row.update(split=split,base_id=k,variant="original")
            key=raw["answerKey"]
            assert key in {o["id"] for o in c}
            lab=dict(dataset=ds,qid=k,base_id=k,gold=[key],state_values=[None]*3,state_op_indices=[])
            sets[split].append((row,lab));kept+=1
            if kept==128:
                break
        assert kept==128,(ds,kept)
    for split,pairs in sets.items():
        pairs.sort(key=lambda p:h("order",p[0]["dataset"],p[0]["qid"]))
        save_part(split,pairs)
    return sets,dict(archive_exclusions=excluded,protected_stems=len(stems),aqua_source=ameta,
                     cs_source=checksum(csfile),scope="Eligible candidates drawn by ID hash from official train. "
                     "Exact-ID project scan of JSON/JSONL/CSV/TSV under results/research/reports/paper/data/build, "
                     "excluding this run and full unlabeled catalog. Near-duplicate and number-template filters "
                     "against archived public input manifests, official AQuA dev/test and CSQA dev, then accepted rows.")


def who():
    used={r["group"] for r in read_rows(OLD/"panel.jsonl") if r["dataset"]=="Who&When-Pro"}
    public=ROOT/"results/kev_unfinetuned_dev/public_inputs.jsonl"
    labels=ROOT/"data/private_labels/p3_formal_v1/dev_labels.jsonl"
    keys={q["trace_id"]:q["gold_step_ids"] for q in read_rows(labels)}
    rows=[]
    for q in sorted(read_rows(public),key=lambda q:h("who-regression",q["trace_id"])):
        state=complete_state(q)
        if not 3<=len(q["criteria"])<=8 or len(state)>8500 or q["group_id"] in used:
            continue
        used.add(q["group_id"])
        k=q["trace_id"];opts=[dict(id=i,text=v) for i,v in q["criteria"].items()]
        row=choice_row("Who&When-Pro",k,state,opts,q["group_id"],"p3_formal_dev")
        row.update(split="who_regression",base_id=k,variant="original",instruction=INSTRUCTIONS["v3"],question_id="decisive_step")
        assert set(keys[k])<={o["id"] for o in opts}
        rows.append((row,dict(dataset=row["dataset"],qid=k,base_id=k,gold=keys[k],state_values=[None]*3,state_op_indices=[])))
        if len(rows)==16:
            break
    assert len(rows)==16
    save_part("who_regression",rows)


def main():
    sets,meta=real()
    who()
    subset=[q for q,_ in sets["real_confirm"]]
    syn=read_rows(OUT/"confirm.jsonl")
    for d in (1,2,4,8):
        subset+=sorted((q for q in syn if q["depth"]==d),key=lambda q:h("RR",q["qid"]))[:8]
    freeze_rows(OUT/"reference_public.jsonl",subset)
    names=("real_train","real_confirm","who_regression","reference_public")
    freeze_rows(OUT/"real_manifest.json",[dict(**meta,public_sha256={n:checksum(OUT/f"{n}.jsonl") for n in names},
        source_code=checksum(__file__),counts={n:dict(Counter(q["dataset"] for q in read_rows(OUT/f"{n}.jsonl"))) for n in names})])
    print("ready",list(names))


if __name__=="__main__":
    main()
