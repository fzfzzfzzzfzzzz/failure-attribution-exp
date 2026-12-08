"""Join the three public cohorts and separately seal the answer keys."""
import json

from kev_menu_followup_data import views2
from kev_menu_followup_layout import OUT, digest, freeze, lines, records


def main():
    used_groups=set()
    summary={}
    for phase in (1,2):
        directory=OUT/f"phase{phase}"
        core=records(directory/"base_questions.jsonl")
        extra=records(directory/"external_questions.jsonl")
        for q in extra:
            ids=[c["id"] for c in q["candidates"]]
            q["views"] = ([dict(view_id="original",arm="original",slot=0,order=ids)]
                          if phase==1 else views2(q))
        qs=core+extra
        labels=records(directory/"base_labels.jsonl")+records(directory/"external_labels.jsonl")
        table={(q["dataset"],q["qid"]): q for q in qs}
        keys={(r["dataset"],r["qid"]):r for r in labels}
        groups={(q["dataset"],q["group"]) for q in qs}
        if table.keys()!=keys.keys() or len(qs)!=len(table) or len(keys)!=len(labels) or groups & used_groups:
            raise ValueError("Duplicate, unscored or overlapping item/group across stages")
        used_groups.update(groups)
        for k,q in table.items():
            ids={c["id"] for c in q["candidates"]}
            if not set(keys[k]["gold"]) or not set(keys[k]["gold"]) <= ids:
                raise ValueError(f"Invalid scoring key for {k}")
            if set(q) & {"gold","label","labels","answerKey","rationale","mistake_reason"}:
                raise ValueError("Scoring key found in public questions")
        public,private=lines(qs),lines(labels)
        freeze(directory/"questions.jsonl",public)
        freeze(directory/"labels.jsonl",private)
        summary[str(phase)]=dict(questions=len(qs),groups=len(groups),
                  public_sha256=digest(public),labels_sha256=digest(private),
                  cohort_sizes={ds:sum(q["dataset"]==ds for q in qs) for ds in sorted({q["dataset"] for q in qs})})
    freeze(OUT/"panels.json",(json.dumps(summary,indent=2,ensure_ascii=False)+"\n").encode())
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
