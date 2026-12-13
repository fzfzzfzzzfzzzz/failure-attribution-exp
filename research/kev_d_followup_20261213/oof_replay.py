"""Repeat the fixed-weight interventions on out-of-fold models only."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from refinement import make
from replay import intervene, tables, write_csv
from evaluate_d import validate, SEEDS
from data import load_bank, labels, read, save, sha


def run(root):
    torch.set_num_threads(2)
    locks = validate(root)
    assignment = read(root/"folds/assignment.json")
    dest = root/"oof_replay"
    dest.mkdir(parents=True,exist_ok=True)
    bank = load_bank("train","cpu")
    ys = labels("train")
    refs = {}
    with gzip.open(root/"evaluation/oof/scores.jsonl.gz","rt",encoding="utf8") as stream:
        for r in map(json.loads,stream):
            if r["model"]=="D":
                refs[r["seed"],r["qid"]] = r["rounds"]
    scored = []
    with gzip.open(dest/"scores.jsonl.gz","xt",encoding="utf8") as archive:
        for s in SEEDS:
            for f in range(5):
                ids = [i for i,r in enumerate(bank.rows) if assignment[r["qid"]]["fold"]==f]
                model = make("D").eval()
                model.load_state_dict(torch.load(root/f"fold{f}"/"weights"/f"D_{s}.pt",map_location="cpu",weights_only=True))
                for start in range(0,len(ids),64):
                    ii = ids[start:start+64]
                    z = intervene(model,bank.batch(ii))
                    for j,i in enumerate(ii):
                        row = bank.rows[i]
                        q,order = row["qid"], row["order"]
                        scores = {k:a[j][:len(order)] for k,a in z.items()}
                        assert refs[s,q][1:]==[scores["000"],scores["111"]]
                        archive.write(json.dumps(dict(seed=s,fold=f,qid=q,order=order,scores=scores),
                                                  separators=(",",":"),allow_nan=False)+"\n")
                        gold = set(ys[q]["gold"])
                        rec = dict(qid=q,seed=s,fold=f,group=assignment[q]["cluster"],framework=ys[q]["framework"],
                                   gold=" ".join(sorted(gold)))
                        for key,values in scores.items():
                            top = order[int(np.argmax(values))]
                            rec["top_"+key] = top
                            rec["hit_"+key] = int(top in gold)
                        rec["flip"] = rec["hit_111"]-rec["hit_000"]
                        scored.append(rec)
    assert len(refs)==len(scored)==bank.n*len(SEEDS)
    result = tables(scored, SEEDS)
    write_csv(dest/"cases.csv",scored)
    save(dest/"summary.json",result)
    save(dest/"checks.json",dict(locks=locks,replayed=len(scored),script=sha(Path(__file__)),
                                 source=sha(Path(__file__).with_name("replay.py"))))
    print(result["contrasts"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
