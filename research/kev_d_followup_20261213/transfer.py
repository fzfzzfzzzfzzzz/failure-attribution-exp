"""Leave one framework out and purge shared tasks in the training partition."""
from pathlib import Path
import argparse
import torch
import numpy as np

from refinement import make,HERE
from train_d import smoke,fit,load_bank,sha,save,read,SEEDS
from evaluate_d import labels, evaluate, predict, archive, static_rows, contrasts

NAMES = ("D","option","fixed","one")
WORLDS = ("magentic-one","debate","dylan","metagpt")


def run(root, frameworks):
    torch.set_num_threads(2)
    bank = load_bank("train","cpu")
    ys = labels("train")
    ids = read(root/"folds/assignment.json")
    for q,y in ys.items():
        y["group"] = ids[q]["cluster"]
    dest = root/"transfer"
    if frameworks==["score"]:
        allpreds = {m:{s:[] for s in SEEDS} for m in NAMES}
        for fw in WORLDS:
            f = dest/fw
            seal = read(f/"seal.json")
            cfg = read(f/"config.json")
            assert seal["config"]==sha(f/"config.json")
            ii = np.array(cfg["evaluation"])
            targets = {bank.rows[i]["qid"]:ys[bank.rows[i]["qid"]] for i in ii}
            assert {v["framework"] for v in targets.values()}=={fw}
            groups = {v["group"] for v in targets.values()}
            assert not groups.intersection(ys[bank.rows[j]["qid"]]["group"] for j in cfg["training"])
            pred = {"tree":static_rows([bank.rows[i] for i in ii],{r["qid"]:r["logits"]["tree"] for r in bank.rows})}
            for m in NAMES:
                pred[m] = {}
                for s in SEEDS:
                    model = make(m).eval()
                    ckpt = f/"weights"/f"{m}_{s}.pt"
                    assert sha(ckpt) == seal[m][str(s)]
                    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
                    pred[m][s] = predict(model,ii,bank,ys)
                    allpreds[m][s].extend(pred[m][s])
            stats = evaluate(pred, targets, f/"eval")
            print(fw,len(cfg["training"]),len(targets),{m:round(x["accuracy"]*100,2) for m,x in stats.items()})
        allpreds["tree"] = static_rows(bank.rows,{r["qid"]:r["logits"]["tree"] for r in bank.rows})
        archive(dest,allpreds)
        evaluate(allpreds,ys,dest/"pooled")
        contrasts(allpreds,ys,None,dest/"pooled")
        return
    for fw in frameworks:
        f = dest/fw
        ii = [i for i,r in enumerate(bank.rows) if ys[r["qid"]]["framework"]==fw]
        held = {ys[bank.rows[i]["qid"]]["group"] for i in ii}
        keep = np.asarray([i for i,r in enumerate(bank.rows) if ys[r["qid"]]["group"] not in held])
        save(f/"config.json",dict(training=keep.tolist(),evaluation=ii,framework=fw,arms=NAMES,
             same_hyperparameters_as=sha(root/"main/config.json"), assignment=sha(root/"folds/assignment.json"),
             source=sha(Path(__file__)),plan=sha(HERE/"TRANSFER.md"),seeds=SEEDS))
        save(f/"smoke.json",smoke(bank,keep,NAMES))
        seen = {}
        checks = {"config":sha(f/"config.json")}
        for m in NAMES:
            checks[m] = {}
            for s in SEEDS:
                log = fit(f,m,s,bank,keep)
                assert seen.setdefault(s,log["order"])==log["order"]
                checks[m][str(s)] = log["sha"]
        save(f/"seal.json",checks)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("frameworks",nargs="+",choices=[*WORLDS,"score"])
    a=p.parse_args()
    run(a.out,a.frameworks)
