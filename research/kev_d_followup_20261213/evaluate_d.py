"""Pool one out-of-fold prediction per trace and seed. Evaluate each split separately."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from refinement import HERE, PREV, make, CORE, ALL
from data import Bank, load_bank, sha, read, save, labels, ROOT, SOURCE, DATA, evaluation_views, features
from score import static_rows, archive, load_native
from metrics import evaluate, _bootstrap
from train_latent import SEEDS


def validate(root):
    locks = {}
    for part in ["main",*(f"fold{j}" for j in range(5))]:
        d = root / part
        seal = read(d/"seal.json")
        cfg = read(d/"config.json")
        assert seal["config"] == sha(d/"config.json")
        assert cfg["folds"] == sha(root/"folds/assignment.json")
        assert cfg["held_fold"] == (-1 if part == "main" else int(part[-1]))
        assert list(seal["weights"]) == list(ALL if part=="main" else CORE)
        for path,h in cfg["hashes"].items():
            assert sha(ROOT/path) == h
        for m, checks in seal["weights"].items():
            for s in SEEDS:
                path = d/"weights"/f"{m}_{s}.pt"
                meta = read(path.with_suffix(".json"))
                assert checks[str(s)] == meta["sha"] == sha(path)
                assert meta["order"] == seal["order"][str(s)]
                assert meta["config"] == seal["config"]
        locks[part] = sha(d/"seal.json")
    return locks


def extra_panel():
    source = SOURCE / "extra"
    proto = read(source/"protocol.json")
    assert proto["parent"] == sha(DATA/"protocol.json")
    assert proto["inputs"] == sha(source/"inputs.jsonl") and proto["extract"]==sha(source/"extract_long.py")
    assert proto["checkpoint"] == read(DATA/"protocol.json")["checkpoint"]
    xs = features.lines(source/"inputs.jsonl")
    items = []
    for i in range(3):
        f = source/f"part{i:02}.jsonl"
        seal = read(f.with_suffix(".json"))
        assert seal["sha256"] == sha(f) and seal["identity"]["protocol"]==sha(source/"protocol.json")
        assert all(seal["identity"]["meta"][k]==v for k,v in proto["checkpoint"].items())
        for row,x in zip(features.lines(f),xs[i::3],strict=True):
            assert row["qid"]==x["qid"] and row["order"]==list(x["menu"])
            row["key"]=f"hidden{i:02}/"+row["file"]
            items.append(row)
    items.sort(key=lambda r:r["qid"])
    # Reuse the ZIP + per-example hash validator, scoped to this additional feature store.
    with patch.object(features,"DATA",source), patch("data.DATA",source), patch("data.records",return_value={"extra":items}):
        bank = Bank("extra","cpu",True)
    meta = read(source/"local/labels_audit.json")
    native = read(source/"local/native_audit.json")
    for m,k,file in ((meta,"labels_sha256","labels"),(native,"native_sha256","native")):
        assert m["inputs_sha256"]==proto["inputs"] and m[k]==sha(source/"local"/(file+".jsonl"))
    ys = {r["qid"]:r for r in features.lines(source/"local/labels.jsonl")}
    keys = {r["qid"]:r for r in features.lines(source/"local/native.jsonl")}
    scores = {}
    for row in items:
        r = keys[row["qid"]]
        assert r["order"]==row["order"]
        x = [r["probabilities"][k] for k in r["order"]]
        assert r["order"][int(np.argmax(x))]==r["choice"]
        scores[r["qid"]] = x
    assert len(items)==len(ys)==len(keys)==18
    return bank,ys,scores


@torch.inference_mode()
def predict(net, indices, bank, ys):
    # Labels only determine the separate, gold-retaining deletion view.
    results = []
    for start in range(0,len(indices),64):
        ii = indices[start:start+64]
        b = bank.batch(ii)
        scores = torch.stack(net(b)[0],1).tolist()
        variants = []
        for v in evaluation_views(bank,ii,b,ys):
            variants.append((net(v)[0][-1].tolist(),v["valid"].sum(1).tolist(),v["ix"].tolist()))
        for j, i in enumerate(ii):
            row = bank.rows[i]
            ids = row["order"]
            rec = dict(qid=row["qid"],tokens=row["tokens"],order=ids,
                       rounds=[z[:len(ids)] for z in scores[j]])
            for view, (z,l,ix) in zip(("shuffle","delete"),variants):
                menu = [ids[a] for a in ix[j][:l[j]]]
                if view=="delete" and len(menu)==len(ids):
                    continue
                rec[view] = dict(order=menu,logits=z[j][:l[j]])
            results.append(rec)
    return results


def write_table(path,records):
    with path.open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def contrasts(preds,ys,folds,folder):
    keys = sorted(ys)
    groups = [ys[k]["group"] for k in keys]
    stats, by_fold, cross = [],[],[]
    outcomes = {}
    for name, runs in preds.items():
        if name not in ALL:
            continue
        hits, nll, choices = [],[],[]
        for seed in SEEDS:
            idx = {r["qid"]:r for r in runs[seed]}
            ch = [[idx[k]["order"][int(np.argmax(z))] for z in idx[k]["rounds"]] for k in keys]
            choices.append(ch)
            hits.append([[int(v in ys[k]["gold"]) for v in menu] for k,menu in zip(keys,ch)])
            losses = []
            for k in keys:
                ids = idx[k]["order"]
                z = np.asarray(idx[k]["rounds"][-1])
                gold = [ids.index(i) for i in ys[k]["gold"]]
                losses.append(np.logaddexp.reduce(z)-np.logaddexp.reduce(z[gold]))
            nll.append(losses)
        y = np.asarray(hits)
        outcomes[name] = y[:,:,-1]
        delta = y[:,:,-1]-y[:,:,1]
        draws = _bootstrap(groups,delta.mean(0)[:,None])
        lo,hi = np.quantile(draws*100,[.025,.975])
        stats.append(dict(model=name,n=len(keys),initial=y[:,:,1].mean(),final=y[:,:,-1].mean(),
            mean_nll=np.mean(nll),delta_pp=100*delta.mean(),low_pp=lo,high_pp=hi,
            first_right=y[:,:,1].sum(),first_wrong=(1-y[:,:,1]).sum(),
            cw=int((delta<0).sum()),wc=int((delta>0).sum()),
            changed=int((np.array(choices)[:,:,1]!=np.array(choices)[:,:,-1]).sum())))
        if folds:
            for j in range(5):
                valid = np.asarray([folds[k]["fold"]==j for k in keys])
                vals = y[:,valid,-1]
                by_fold.append(dict(fold=j,model=name,n=int(valid.sum()),accuracy=vals.mean(),
                    **{f"s{s}":v.mean() for s,v in zip(SEEDS,vals)}))
    for m,ref in (("D","fixed"),("D","one"),("D","none"),("rival","rival_fixed"),("rival","D")):
        z = outcomes[m]-outcomes[ref]
        for seed,y in zip(SEEDS,z):
            cross.append(dict(model=m,ref=ref,seed=seed,losses=int((y<0).sum()),
                              gains=int((y>0).sum()),delta_pp=100*y.mean()))
    write_table(folder/"within.csv",stats)
    write_table(folder/"seed_contrasts.csv",cross)
    if folds:
        write_table(folder/"folds.csv",by_fold)


def main(root):
    torch.set_num_threads(2)
    locks = validate(root)
    assignments = read(root/"folds/assignment.json")
    seal = dict(locks=locks,code=sha(Path(__file__)),evaluator=sha(PREV/"metrics.py"),
                assignments=sha(root/"folds/assignment.json"))
    save(root/"evaluation_lock.json",seal)
    seen = set()
    for tag in ("oof","dev","test","framework_holdout","ww","extra"):
        folder = root/"evaluation"/tag
        folds = assignments if tag=="oof" else None
        if tag=="extra":
            bank,ys,native = extra_panel()
        else:
            split = "train" if folds else tag
            bank,ys = load_bank(split,"cpu"), labels(split)
            native = None if folds else load_native(tag)
        assert set(ys)=={r["qid"] for r in bank.rows}
        if folds:
            for q,r in ys.items():
                r["group"] = folds[q]["cluster"]
        groups = {r["group"] for r in ys.values()}
        assert seen.isdisjoint(groups)
        seen.update(groups)
        if (folder/"complete.json").exists():
            info = read(folder/"complete.json")
            assert info["seal"] == sha(root/"evaluation_lock.json")
            assert all(sha(folder/f)==h for f,h in info["files"].items())
            continue
        folder.mkdir(parents=True,exist_ok=True)
        preds = dict(tree=static_rows(bank.rows,{r["qid"]:r["logits"]["tree"] for r in bank.rows}))
        if native:
            preds["native"] = static_rows(bank.rows,native)
        partitions = defaultdict(list)
        for i,r in enumerate(bank.rows):
            part = "fold"+str(folds[r["qid"]]["fold"]) if folds else "main"
            partitions[part].append(i)
        for name in (CORE if folds else ALL):
            runs = {s:[] for s in SEEDS}
            for part,ii in partitions.items():
                for s in SEEDS:
                    path = root/part/"weights"/f"{name}_{s}.pt"
                    net = make(name)
                    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                    runs[s].extend(predict(net.eval(),ii,bank,ys))
            preds[name] = runs
        archive(folder,preds)
        stats = evaluate(preds,ys,folder)
        contrasts(preds,ys,folds,folder)
        save(folder/"complete.json",dict(n=bank.n,groups=len(groups),parity=bank.parity,
             seal=sha(root/"evaluation_lock.json"),files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
        print(tag,bank.n,len(groups),{m:round(r["accuracy"]*100,2) for m,r in stats.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
