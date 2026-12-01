"""Prespecified single-case controls for the dropped option's wording and position."""
import json
from pathlib import Path
from tokenizers import Tokenizer


def main():
    root = Path(__file__).resolve().parents[1]
    output = root/"results/kev_qwen_flip_20261128"
    case = next(r for r in map(json.loads,(output/"public_cases.jsonl").read_text(encoding="utf-8").splitlines())
                if r["trace_id"]=="gaia_magentic-one_0131")
    freeze = json.loads((root/"data/splits/p3_formal_v1_freeze.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(root/freeze["prompt_config"]["tokenizer_json"]))
    old = case["full_criteria"]["s0001"]
    options = {"original":old, "neutral":"Agent orchestrator; [output] This is the first step in the record",
               "paraphrase":"Agent orchestrator; [output] Return the answer in a short, clear"}
    lengths = {k:len(tokenizer.encode("s0001: "+v,add_special_tokens=False).ids) for k,v in options.items()}
    assert len(set(lengths.values()))==1, lengths
    rows = []
    for name,text in options.items():
        for position in ("first","last"):
            menu = {"s0001":text,**case["reduced_criteria"]} if position=="first" else {**case["reduced_criteria"],"s0001":text}
            rows.append(dict(case,trace_id=name+"_"+position,full_criteria=menu))
    path = output/"gaia_controls.jsonl"
    path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows),encoding="utf-8")
    print(lengths)


if __name__=="__main__":
    main()
