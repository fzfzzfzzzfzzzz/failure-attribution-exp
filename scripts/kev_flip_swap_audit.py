"""Match each native replay to its archive and summarize crossed pointer readouts."""
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"results/kev_qwen_flip_20261128"
OUT = RUN/"evaluation"
TABLES = ("full_full","reduced_full","full_reduced","reduced_reduced")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def indexed(rows):
    values={r["trace_id"]:r for r in rows}
    assert len(values)==len(rows)
    return values


def main():
    source = ROOT/"scripts/kev_flip_readout_swap.py"
    main_file,control_file = OUT/"kev_swap.json",OUT/"gaia_swap.json"
    experiment,control=read(main_file),read(control_file)
    for run,name in ((experiment,"public_cases"),(control,"gaia_controls")):
        assert run["inputs_sha256"]==sha(RUN/(name+".jsonl")) and run["source_sha256"]==sha(source)
    rows=indexed(experiment["rows"])
    reference=indexed([json.loads(s) for s in (RUN/"kev_reference.jsonl").read_text(encoding="utf8").splitlines()])
    assert rows.keys()==reference.keys()
    groups=Counter()
    tested=0
    max_probability_error=0.0
    pair_rows=[]
    for tid,row in rows.items():
        expected=reference[tid]
        for table,n in row["native"].items():
            exp=expected[table+"_probs"]
            assert set(exp)==set(n)
            error=max(abs(n[k]-exp[k]) for k in n)
            assert error<=0.0000501, (tid,table,error)
            max_probability_error=max(max_probability_error,error)
        logits=row["common_logits"]
        for a,b in combinations(logits["full_full"],2):
            m={t:logits[t][a]-logits[t][b] for t in TABLES}
            raw=next(p for p in expected["pairs"] if (p["left"],p["right"])==(a,b))
            assert not raw["tied"] and raw["reversed"]==(m["full_full"]*m["reduced_reduced"]<0)
            tested+=1
            if raw["reversed"]:
                assert m["reduced_full"]!=0 and m["full_reduced"]!=0
                q=m["full_full"]*m["reduced_full"]<0
                k=m["full_full"]*m["full_reduced"]<0
                which=("either_alone" if q and k else "decide_only" if q else "option_only" if k else "both_required")
                groups[which]+=1
                pair_rows.append(dict(trace_id=tid,first=a,second=b,first_minus_second=m,pattern=which))
    gaia=rows["gaia_magentic-one_0131"]
    controls={}
    for row in control["rows"]:
        assert row["native"]["reduced"]==gaia["native"]["reduced"]
        wide=row["common_logits"]["full_full"]
        controls[row["trace_id"]]=dict(full_choice=max(row["native"]["full"],key=row["native"]["full"].get),
                                       gap_3_minus_2=wide["s0003"]-wide["s0002"],probabilities=row["native"]["full"])
    assert controls["original_first"]["probabilities"]==gaia["native"]["full"]
    assert tested==69 and sum(groups.values())==17
    data=dict(passed=True,native_menus_verified=2*len(rows),max_probability_error=max_probability_error,
              pairs=tested,reversal_patterns=dict(groups),flipped_pairs=pair_rows,gaia_controls=controls,
              gaia_swap_3_minus_2={k:v["s0003"]-v["s0002"] for k,v in gaia["common_logits"].items()},
              sources={f.name:sha(f) for f in (source,main_file,control_file)})
    (OUT/"swap_summary.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data["reversal_patterns"],data["gaia_swap_3_minus_2"])
    print({k:round(v["gap_3_minus_2"],4) for k,v in controls.items()})


if __name__=="__main__":
    main()
