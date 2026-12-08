"""Independently establish all answers and structural guarantees for the identical-menu replication."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from choice_response_data import as_jsonl, frozen_write, rows, sha
from kev4b_invariance_exact_audit import FORMATS, NUMBER, TABLE_FIELDS, expr, literal_answer, parse_relation


HERE=Path(__file__).resolve().parents[1]
STUDY=HERE/"results/kev4b_invariance_replication_20261202"
OUT=STUDY/"matched_audit"


def save(name,data):
    frozen_write(OUT/name,(json.dumps(data,indent=2,ensure_ascii=False)+"\n").encode())


def infer():
    public=rows(STUDY/"matched_inputs.jsonl")
    facts={r["qid"]:r for r in rows(STUDY/"matched_facts.jsonl")}
    annotations={r["qid"]:r for r in rows(STUDY/"matched_annotations.jsonl")}
    assert len(public)==len(set(r["qid"] for r in public))==len(facts)==len(annotations)==480
    prior_stems={r["evidence"] for r in rows(HERE/"results/kev4b_invariance_20261202/exact_inputs.jsonl")}
    assert len(set(r["evidence"] for r in public))==480 and prior_stems.isdisjoint(r["evidence"] for r in public)
    inferred=[]
    blocks=defaultdict(list)
    hits=[]
    for r in public:
        qid,stem=r["qid"],r["evidence"]
        f,ann=facts[qid],annotations[qid]
        fam,split,grp=r["source_split"],r["split"],r["group"]
        assert (fam,split,grp)==(f["family"],f["wave"],f["group"])
        assert NUMBER.sub("{n}",stem)==FORMATS[fam]
        operands=list(map(Fraction,NUMBER.findall(stem)))
        answer=literal_answer(fam,operands)
        in_table=[operands[0],operands[2],operands[1]] if fam=="chase" else operands
        assert in_table==f["operands"]
        header,*lines=ann["table"].splitlines()
        fields=[s.rsplit(": ",1) for s in lines]
        assert header=="Given quantities:" and tuple(k for k,_ in fields)==TABLE_FIELDS[fam]
        assert [Fraction(v) for _,v in fields]==in_table
        cands=r["candidates"]
        assert [c["id"] for c in cands]==list("ABCDE") and all(NUMBER.fullmatch(c["text"]) for c in cands)
        vs=[Fraction(c["text"]) for c in cands]
        assert len(set(vs))==5 and answer in vs
        gold=cands[vs.index(answer)]["id"]
        for typ,prefix in (("relation","Let x denote the requested number. An equivalent relation is "),
                           ("inverse","Let x denote the requested number. It must satisfy ")):
            left,right=parse_relation(ann[typ],prefix)
            for v in vs:
                assert (expr(left,v)==expr(right,v))==(v==answer)
        for field,text in [("stem",stem)]+[(field,ann[field]) for field in ("table","relation","inverse")]:
            if answer in map(Fraction,NUMBER.findall(text)):
                hits.append(dict(qid=qid,field=field,value=str(answer)))
        inferred.append(dict(qid=qid,group=grp,family=fam,split=split,answer=gold,value=str(answer)))
        blocks[grp].append((fam,split,tuple((v["id"],v["text"]) for v in cands),gold))
    assert len(blocks)==96
    distribution=Counter()
    for bank in blocks.values():
        assert len(bank)==5 and len(set(x[:3] for x in bank))==1 and {x[3] for x in bank}==set("ABCDE")
        distribution[bank[0][:2]]+=1
    assert len(distribution)==16 and set(distribution.values())=={6}
    digest=frozen_write(OUT/"independent_keys.jsonl",as_jsonl(inferred))
    summary=dict(items=len(public),distinct_stems=len(public),previous_stem_exact_overlaps=0,shared_menu_blocks=len(blocks),
                 families=len(FORMATS),waves=2,blocks_per_family_wave=6,questions_per_block=5,
                 candidate_checks_per_equation=480*5,exact_ast_candidate_checks=480*5*2,literal_value_mentions=hits,
                 correct_labels_per_identical_menu=list("ABCDE"),
                 deterministic_answer_from_only_ordered_choices="Exactly one correct of five per block, so 96/480.",
                 independent_keys_sha256=digest,code_sha256=sha(Path(__file__).read_bytes()))
    save("pre_key_checks.json",summary)
    print("Frozen without source keys",digest,"literal-valued mentions",len(hits))


def compare():
    pre=json.loads((OUT/"pre_key_checks.json").read_bytes())
    assert sha((OUT/"independent_keys.jsonl").read_bytes())==pre["independent_keys_sha256"]
    keys={q["qid"]:q["gold"] for q in rows(STUDY/"matched_labels.jsonl")}
    answers=rows(OUT/"independent_keys.jsonl")
    assert set(keys)=={q["qid"] for q in answers}
    discrepancies=[q["qid"] for q in answers if keys[q["qid"]]!=[q["answer"]]]
    save("summary.json",pre | dict(verified_keys=len(answers)-len(discrepancies), disagree=discrepancies,
                                   official_sha256=sha((STUDY/"matched_labels.jsonl").read_bytes())))
    assert not discrepancies
    print("Matched 480/480")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("infer","compare"))
    OUT.mkdir(exist_ok=True)
    (infer if parser.parse_args().action=="infer" else compare)()
