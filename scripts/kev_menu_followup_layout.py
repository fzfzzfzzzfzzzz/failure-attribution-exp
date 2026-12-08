"""Build the paired menus from a sealed, label-free 9B baseline."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZERS = [
    ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/1001bb4d826a52d1f399e183466143f4da7b741b",
    ROOT / ".cache/menu_followup_tokenizer_27b",
]
OUT = ROOT / "results/kev_menu_followup_20261204"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def freeze(path, blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Frozen output differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(blob)


def lines(items):
    return b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode() for row in items)


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def option_tokens(tok, key, text):
    value = (key + ": " + text) if text else key
    value = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", value)
    return tok.encode(value, add_special_tokens=False).ids


def neutral_text(key, text, tokenizers):
    target = [len(option_tokens(tok, key, text)) for tok in tokenizers]
    generic = ("The entry appears in the list. This entry has a description. "
               "The list includes the entry in its current form.").split()
    # First use ordinary neutral prose. Short fields such as numbers may take only one token.
    for count in range(1, max(target) + 2):
        neutral = " ".join(generic[i % len(generic)] for i in range(count))
        if neutral != text and all(len(option_tokens(t, key, neutral)) == n for t,n in zip(tokenizers, target)):
            return neutral, target
    for token in ("item", "text", "entry", "."):
        for count in range(1, max(target)+2):
            neutral = " ".join([token]*count)
            if neutral != text and all(len(option_tokens(t, key, neutral)) == n for t,n in zip(tokenizers, target)):
                return neutral, target
    raise ValueError(f"Cannot match replacement length for {key}: {target}")


def layouts(q, base, tokenizers):
    ids = [c["id"] for c in q["candidates"]]
    if base["order"] != ids or base["model"] != "Kev-9B" or base["view_id"] != "original":
        raise ValueError("Reference baseline does not match original question")
    rank = sorted(range(len(ids)), key=lambda i:-base["logits"][i])
    a,b = [ids[i] for i in rank[:2]]
    remainder = [i for i in ids if i not in (a,b)]
    j = min(remainder, key=lambda v:digest(json.dumps(["menu-j",q["dataset"],q["qid"],v],
                  ensure_ascii=False,separators=(",",":")).encode()))
    rest = [i for i in remainder if i != j]
    texts = {c["id"]:c["text"] for c in q["candidates"]}
    neutral, lengths = neutral_text(j, texts[j], tokenizers)
    views = [dict(view_id="original",arm="original",slot=0,order=ids)]
    for orientation, (first,second) in (("AB",(a,b)),("BA",(b,a))):
        for pos, head in (("front",[j,first,second]),("middle",[first,j,second]),("back",[first,second,j])):
            for cond in ("full","neutral","drop"):
                order = [i for i in head + rest if cond != "drop" or i != j]
                v = dict(view_id=f"{orientation}_{pos}_{cond}", orientation=orientation, position=pos,
                         condition=cond, order=order)
                if cond == "neutral":
                    v["overrides"] = {j:neutral}
                views.append(v)
    return dict(q, A=a,B=b,J=j, reference_top_tie=(base["logits"][rank[0]]==base["logits"][rank[1]]),
                reference_second_tie=(base["logits"][rank[1]]==base["logits"][rank[2]]),
                reference_original_input_sha256=base["input_ids_sha256"],j_option_tokens=lengths, views=views)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",type=Path,default=OUT/"phase1")
    args = p.parse_args()
    src = args.phase/"questions.jsonl"
    pred = args.phase/"baseline/kev9/predictions.jsonl"
    done = json.loads(pred.with_name("complete.json").read_bytes())
    if done["predictions_sha256"] != digest(pred.read_bytes()):
        raise ValueError("Reference prediction hash differs from seal")
    qs = records(src)
    preds = records(pred)
    table = {(r["dataset"],r["qid"]):r for r in preds}
    if set(table) != {(q["dataset"],q["qid"]) for q in qs} or len(qs) != len(preds):
        raise ValueError("Reference panel incomplete")
    toks = [Tokenizer.from_file(str(t/"tokenizer.json")) for t in TOKENIZERS]
    panel = [layouts(q,table[q["dataset"],q["qid"]],toks) for q in qs]
    blob = lines(panel)
    freeze(args.phase/"menus.jsonl",blob)
    info = dict(public_sha256=digest(src.read_bytes()), baseline_sha256=digest(pred.read_bytes()),
                menus_sha256=digest(blob), counts=dict(Counter(q["dataset"] for q in panel)),
                views=sum(len(q["views"]) for q in panel), top_ties=sum(q["reference_top_tie"] for q in panel),
                second_ties=sum(q["reference_second_tie"] for q in panel))
    freeze(args.phase/"layout_manifest.json",(json.dumps(info,indent=2)+"\n").encode())
    print(info)


if __name__ == "__main__":
    main()
