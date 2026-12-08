"""Freeze a second panel for the unchanged native/tree and nested generation comparisons."""
from pathlib import Path

from kev4b_csqa_duels_data import LexicalIndex, menu_issue
from kev4b_signal_newdata import words
from system_one_panel import ROOT, OUT, choice_row, rank, read_rows, freeze_rows, digest


def main():
    previous = read_rows(OUT/"panel.jsonl") + read_rows(OUT/"train.jsonl")
    aq = ROOT/"results/kev4b_aqua_depth_20261202"
    cs = ROOT/"results/kev4b_csqa_duels_20261202"
    cs_src=ROOT/".cache/kev_mcq_sources/commonsenseqa_official_train.jsonl"
    hist=ROOT/"results/kev4b_reasoning_ablation_20261202/inputs.jsonl"
    exclude=previous+read_rows(hist)+read_rows(cs/"train_inputs.jsonl")
    block_ids={(q["dataset"],q["qid"].removesuffix("_1")) for q in exclude}
    candidates=read_rows(aq/"train_inputs.jsonl")
    lookup={(r["dataset"],r["qid"]):r["gold"] for r in read_rows(aq/"train_labels.jsonl")}
    for raw in read_rows(cs_src):
        k,q=raw["id"],raw["question"]
        if menu_issue(q):
            continue
        opts=[dict(id=c["label"],text=c["text"]) for c in q["choices"]]
        candidates.append(choice_row("CommonsenseQA",k,q["stem"],opts,k.removesuffix("_1"),"train"))
        lookup["CommonsenseQA",k]=[raw["answerKey"]]
    index=LexicalIndex()
    for q in exclude:
        index.add(words(q["evidence"]))
    panel=[]
    for ds in ("AQuA-RAT","CommonsenseQA"):
        count=0
        for q in sorted((q for q in candidates if q["dataset"]==ds),key=lambda q:rank("confirm-v1",ds,q["qid"])):
            family=(ds,q["qid"].removesuffix("_1"))
            tokens=words(q["evidence"])
            if family in block_ids or index.reason(tokens):
                continue
            block_ids.add(family)
            index.add(tokens)
            panel.append(dict(q, split="confirmation"))
            count+=1
            if count==48:
                break
        assert count==48
    panel.sort(key=lambda q:rank("confirm-display",q["dataset"],q["qid"]))
    freeze_rows(OUT/"confirmation.jsonl",panel)
    keys=[]
    for q in panel:
        gold=lookup[q["dataset"],q["qid"]]
        assert len(gold)==1 and set(gold)<={c["id"] for c in q["candidates"]}
        keys.append(dict(dataset=q["dataset"],qid=q["qid"],gold=gold))
    freeze_rows(OUT/"confirmation_labels.jsonl",keys)
    names=("confirmation.jsonl","confirmation_labels.jsonl","panel.jsonl","train.jsonl")
    freeze_rows(OUT/"confirmation_plan.json",[dict(n=96,per_task=48,cohort="official train, within-source confirmation",
            methods=["E0","E6","E1","E2@640","E2@1536"],seed="confirm-v1",base_prompt="same as initial E1/E2, no CoT",
            comparison="Exact nested first 640 IDs versus full 1536 trajectory; frozen strict parser. All prespecified methods reported.",
            selection="SHA256 by dataset and ID, blocking current train/dev/evaluation, previous 64 math IDs, prior CSQA duel IDs, and near-duplicate stems from these pools. No accuracy or labels used.",
            code_sha256=digest(Path(__file__).read_bytes()), hashes={n:digest((OUT/n).read_bytes()) for n in names})])
    print("Frozen:",len(panel),digest((OUT/"confirmation.jsonl").read_bytes()))


if __name__ == "__main__":
    main()
