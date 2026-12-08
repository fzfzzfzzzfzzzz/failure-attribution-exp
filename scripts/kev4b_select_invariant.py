"""Answer unlabeled five-choice JSONL questions on the project's native offline KEV-4B runner."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from choice_response_models import open_model
from kev4b_invariance_design import FORMATS, WORDS
from kev4b_signal_collect import gpu_row, reject_labels


IDS=list("ABCDE")
DEFAULT_INSTRUCTION="Choose the correct answer to the question from the available choices."


def select(row, model, rule):
    reject_labels(row)
    stem=row["evidence"]
    menu={k["id"]:k["text"] for k in row["candidates"]}
    if not isinstance(stem,str) or not stem.strip() or list(menu)!=IDS or len(row["candidates"])!=5:
        raise ValueError("Provide a question and five ordered, uniquely identified A–E choices.")
    if len(set(menu.values()))!=5 or not all(isinstance(t,str) and t.strip() for t in menu.values()):
        raise ValueError("Each choice needs a distinct, nonempty text.")
    instruction=row.get("instruction",DEFAULT_INSTRUCTION)
    if rule=="neutral":
        queries=[(f"word{i}",stem,w) for i,w in enumerate(WORDS,1)]
        queries.extend((f"format{i}",f.format(stem=stem),instruction) for i,f in enumerate(FORMATS,1))
    else:
        annotations=row["annotations"]
        if not all(isinstance(annotations.get(k),str) and annotations[k].strip() for k in ("table","relation","inverse")):
            raise ValueError("Structured selection requires the quantity table and both unsolved equivalent relations.")
        queries=[("original",stem,instruction)]+[(k,stem+"\n\n"+annotations[k],instruction)
                                                for k in ("table","relation","inverse")]
    views={}
    for name,state,prompt in queries:
        observed=model.score(state,menu,instruction=prompt,question_id=row.get("question_id","answer"))
        logits=observed["logits"]
        if list(logits)!=IDS:
            raise ValueError("Native readout did not preserve all five identities.")
        views[name]=softmax([logits[k] for k in IDS])
    support=np.mean(list(views.values()),axis=0)
    choice=IDS[int(np.argmax(support))]
    return {"qid":row.get("qid"),"choice":choice,"answer_text":menu[choice],
            "mean_probability":dict(zip(IDS,support.tolist())),
            "view_choices":{name:IDS[int(np.argmax(p))] for name,p in views.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True,help="JSONL with evidence, candidates, optional qid and instruction")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True,help="Physical GPU number on the configured lab machine")
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--rule",choices=("neutral","structured"),default="neutral")
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve():
        p.error("Input and output must have different paths.")
    with args.input.open(encoding="utf-8-sig") as stream:
        rows=[json.loads(line) for line in stream if line.strip()]
    if not rows:p.error("Input has no questions.")
    gpu_row(args.gpu)
    with open_model("native",gpu=args.gpu,dtype="bf16",label_mode="stable",root=args.root) as model:
        results=[select(q,model,args.rule) for q in rows]
    with args.output.open("w",encoding="utf-8",newline="\n") as stream:
        for row in results:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    print(f"Selected one answer on {len(rows)} questions.",file=sys.stderr)


if __name__=="__main__":
    main()
