"""Check frozen hints under local vocabulary files, without loading model weights."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from system_one_followup_cf_data import OUT


def check_file(path, tokenizer):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    cells = defaultdict(dict)
    for r in rows:
        cells[r["base_id"]][r["hint_condition"]] = r["question"]
    mismatches = []
    lengths = Counter()
    for base, arms in cells.items():
        encoded = {hint:len(tokenizer.encode(q, add_special_tokens=False).ids) for hint,q in arms.items()}
        delta = tuple(encoded[k]-encoded["none"] for k in ("correct","wrong","irrelevant"))
        lengths[str(delta)] += 1
        if len(set(delta)) != 1:
            mismatches.append(base)
    return {"program_bodies":len(cells), "different_hint_length":mismatches, "token_increments":lengths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocabularies", nargs="+", help="LABEL=path/to/tokenizer.json")
    args = parser.parse_args()
    output = {}
    for entry in args.vocabularies:
        name,loc = entry.split("=",1)
        path = Path(loc)
        tok = Tokenizer.from_file(str(path))
        output[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            confirm=check_file(OUT/"counterfactual.jsonl",tok),
                            smoke=check_file(OUT/"smoke.jsonl",tok))
    print(json.dumps(output,indent=2,ensure_ascii=False))
