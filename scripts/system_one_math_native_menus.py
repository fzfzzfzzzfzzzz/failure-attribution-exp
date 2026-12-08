"""Create a separately reported, answer-key-audited native sensitivity panel."""
import random
from collections import Counter

from system_one_math_data import OUT, freeze, rank, read_rows, checksum


# Each addition is a content-specific, manually verified wrong answer absent from the native menu.
# The recorded original gold text catches source/version drift before creating any variant.
CASES = {
    "AQuA-RAT/13": ("36 minutes", "30 minutes", "Five cycles of the six-minute machine, ignoring the slower machine."),
    "MathQA/2156": ("$ 1200", "$ 1400", "Charges the initial visit price for all forty repeat visits."),
    "MathQA/715": ("49", "98", "Subtracts the sum of squares from the squared sum but omits division by two."),
    "MMLU-elementary_mathematics/148": ("25", "16", "Returns the multiplication subresult before adding nine."),
    "MMLU-college_mathematics/12": ("0", "4", "Identical subspaces attain dimension four, which is possible."),
    "MMLU-high_school_mathematics/139": ("8.6", "74", "Returns the squared magnitude before the square root."),
}


def main():
    originals={r["base_id"]:r for r in read_rows(OUT/"compact.jsonl") if r["variant"]=="original"}
    rows=[]
    for base,(gold_text,addition,reason) in CASES.items():
        r=originals[base];opts=r["choices"];ids=r["option_ids"];n=len(ids)
        assert opts[r["gold"]]==gold_text and addition not in opts and len(set(opts))==n
        rng=random.Random(rank("native_menu_extension",base))
        original=list(range(n));shuffled=original.copy()
        while shuffled in (original,original[::-1]):
            rng.shuffle(shuffled)
        wrong=[i for i in original if i!=r["gold"]];rng.shuffle(wrong)
        include={k:[i for i in original if i not in wrong[:m]] for k,m in [("drop_one",1),("drop_multiple",2)]}
        added=original.copy();added.insert(rng.randrange(n+1),n)
        orders={"original":original,"reverse":original[::-1],"shuffle":shuffled,**include,"add_distractor":added}
        menu=[*opts,addition];keys=[*ids,"extra"]
        for kind,order in orders.items():
            rows.append(dict(r,item_id=base+"/"+kind,variant=kind,
                             choices=[menu[i] for i in order],option_ids=[keys[i] for i in order],gold=order.index(r["gold"])))
    assert len(rows)==len({r["item_id"] for r in rows})==36
    assert Counter(r["variant"] for r in rows)=={k:6 for k in orders}
    path=OUT/"native_options_exploratory.jsonl"
    freeze(path,rows)
    freeze(OUT/"native_options_exploratory_manifest.json",dict(n=36,bases=6,sha256=checksum(path),
           source_sha256=checksum(OUT/"compact.jsonl"),cases=CASES,
           scope="Six deliberately selected numeric or dimension questions with plausible verified extra choices; exploratory."))


if __name__=="__main__":
    main()
