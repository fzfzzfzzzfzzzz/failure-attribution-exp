"""Replay D under archived real Tree decision queries for shortened menus.

A = full original forward. B = A restricted to survivors. F = recompute the reader
on those survivors with the old full-query vector. C = recompute the reader with
the separately archived shortened-menu decision vector and its pointer scores.
Each comparison uses stable step IDs. Training labels never determine deletions.
"""
import argparse
import csv
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "results/kev_latent_20261213/run01"
STUDY = ROOT / "results/kev_d_followup_20261213"
sys.path.insert(0, str(HERE.parent / "kev_latent_20261213"))
from data import DATA, SOURCE, load_bank, view, Pointer, sha, read, labels, features, D
from competition_eval import load_queries
from metrics import _bootstrap, _rank
from prefix import prefix_bank
from model import create, Config

NAMES = ("D", "fixed", "none", "rival", "rival_fixed", "one", "ctx_D", "ctx_B_local")
SEEDS = (41, 42, 43)
SPLITS = ("test", "framework_holdout", "ww")


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, ensure_ascii=False, indent=2)


def csv_write(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cache():
    q = load_queries()
    src = read(DATA / "protocol.json")
    assert sha(D / "inputs.jsonl") == src["D"]
    rows = features.lines(DATA / "remove.jsonl")
    requests = {x["qid"]:x["menus"] for x in rows}
    assert len(requests) == len(rows) == 545 and q.keys() == requests.keys()
    real = {x["qid"]:x["short"] for x in features.lines(D / "inputs.jsonl")}
    assert len(real) == 134
    for i in range(3):
        meta = read(DATA/f"menu{i}.json")["meta"]
        assert all(meta[k] == v for k,v in src["checkpoint"].items())
    for row in features.lines(DATA/"inputs.jsonl"):
        if row["split"] not in SPLITS:
            continue
        key, order = row["qid"], list(row["menu"])
        remove = min(order, key=lambda x:sha256(f"{key}|{x}|20261213".encode()).digest())
        expected = dict(real.get(key,{}),drop_one=[s for s in order if s != remove])
        assert expected == requests[key]
        assert set(q[key]) == set(expected) | {"full"}
        assert all(keep and keep == [x for x in order if x in keep] for keep in expected.values())
    return q, requests


def get_models(main):
    from refinement import make
    lock = read(OLD/"prefix/lock.json")
    old = read(OLD/"lock.json")
    assert read(main/"config.json")["held_fold"] == -1
    models, hashes = {}, {}
    for name in NAMES:
        for seed in SEEDS:
            folder = OLD/"prefix" if name.startswith("ctx_") else main
            f = folder/"weights"/f"{name}_{seed}.pt"
            h = sha(f)
            if name.startswith("ctx_"):
                assert h == lock["weights"][name][str(seed)]
                model = create(Config(**lock["models"][name]["cfg"]))
            else:
                meta = read(f.with_suffix(".json"))
                assert h == meta["sha"] and meta["config"] == sha(main/"config.json")
                assert (meta["name"],meta["seed"]) == (name,seed)
                if name in ("D","one"):
                    assert h == old["weights"]["D" if name=="D" else "D_r1"][str(seed)]
                model = make(name)
            model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            models[name,seed] = model.eval()
            hashes[f.name] = h
    return models, hashes


def revised(b, query, ptr):
    q = ptr.q(query)
    keys = ptr.k(b["options"]).gather(1,b["ix"][...,None].expand(-1,-1,256))
    z = ((keys*q[:,None]).sum(-1)/16).masked_fill(~b["valid"],-torch.inf)
    return dict(b, decision=query, pointer_q=q, base=z)


def batches(bank, queries, requests, ptr, audit, context=False):
    for ii, full in bank.batches(32):
        rows = [bank.rows[i] for i in ii]
        ids = [r["qid"] for r in rows]
        if not context:
            q = torch.stack([queries[key]["full"] for key in ids])
            assert torch.equal(full["decision"], q)
            recovered = revised(full,q,ptr)["base"]
            delta = (recovered-full["base"])[full["valid"]].abs().max().item()
            assert delta < 1e-4 and torch.equal(recovered.argmax(-1), full["base"].argmax(-1))
            audit["full_replay_max"] = max(audit["full_replay_max"], delta)
            audit["full_replay_n"] += len(rows)
        shortened = []
        for arm in requests[ids[0]]:
            lists = [requests[key][arm] for key in ids]
            k = max(map(len,lists))
            # Keep the chronology unchanged even for one-candidate shortlists.
            ix = torch.zeros(len(ii),k,dtype=torch.long)
            valid = torch.arange(k)[None] < torch.tensor(list(map(len,lists)))[:,None]
            for j,(r,keep) in enumerate(zip(rows,lists)):
                ix[j,:len(keep)] = torch.tensor([r["order"].index(x) for x in keep])
            fixed = view(full,ix,valid)
            fresh = fixed if context else revised(fixed,torch.stack([queries[key][arm] for key in ids]),ptr)
            assert fresh["steps"] is full["steps"] and fresh["mask"] is full["mask"]
            shortened.append((arm,lists,fixed,fresh))
        yield rows,full,shortened


def changes(z1,z2,keep,prefix):
    j,k = np.triu_indices(len(keep),1)
    a,b = z1[j]-z1[k],z2[j]-z2[k]
    rank = _rank(dict(zip(keep,z1)),dict(zip(keep,z2)))
    return {prefix+"_rank":rank, prefix+"_inv":int(np.count_nonzero(a*b < 0)),
            prefix+"_gap":float(np.ptp(z2-z1)),prefix+"_switch":int(z1.argmax()!=z2.argmax())}


def example(split,source,arm,keep,name,seed,ys,a,b,f,c):
    qid,order = source["qid"],source["order"]
    label = ys[qid]
    gold = set(label["gold"])
    available = set(keep)
    assert gold and gold<=set(order)
    status = "intact" if gold<=available else "partial" if gold & available else "lost"
    panel = "singleton" if len(keep)==1 else "unchanged" if keep==order else "short"
    tops = dict(A=order[int(a.argmax())],B=keep[int(b.argmax())],
                F=keep[int(f.argmax())],C=keep[int(c.argmax())])
    hits = {k+"_hit":int(v in gold) for k,v in tops.items()}
    assert status!="lost" or not (hits["B_hit"] or hits["F_hit"] or hits["C_hit"])
    assert tops["A"] not in available or tops["A"]==tops["B"]
    return dict(split=split,arm=arm,qid=qid,group=label["group"],model=name,seed=seed,
                status=status,panel=panel,n_full=len(order),n_left=len(keep),
                gold=" ".join(sorted(gold)),protected=int(tops["A"] in available),
                **tops,**hits,**changes(b,c,keep,"BC"),**changes(b,f,keep,"BF"),**changes(f,c,keep,"FC"))


def summaries(cases):
    buckets = defaultdict(list)
    for r in cases:
        for arm in ([r["arm"]] if r["arm"]=="drop_one" else [r["arm"],"pooled"]):
            for status in (r["status"],"any"):
                for panel in (r["panel"],"any"):
                    buckets[r["split"],arm,status,panel,r["model"]].append(r)
    result = []
    for (split,arm,status,panel,name),rs in sorted(buckets.items()):
        def count(k):
            return sum(r[k] for r in rs)
        n = len(rs)
        assert n%len(SEEDS)==0
        info = dict(split=split,arm=arm,status=status,panel=panel,model=name,
                    menus=n//len(SEEDS),groups=len(set(r["group"] for r in rs)),
                    menu_seed=n,protected=count("protected"))
        for key in ("A","B","F","C"):
            info[key+"_correct"] = count(key+"_hit")
            info[key+"_acc"] = count(key+"_hit")/n
        for p in ("BC","BF","FC"):
            a,b = (k+"_hit" for k in p)
            ranks = [r[p+"_rank"] for r in rs if r[p+"_rank"] is not None]
            info[p+"_rank"] = float(np.mean(ranks)) if ranks else None
            info[p+"_inv"] = count(p+"_inv")
            info[p+"_switch"] = count(p+"_switch")
            info[p+"_protected_switch"] = sum(r[p+"_switch"]*r["protected"] for r in rs)
            info[p+"_gap_gt_0p001"] = sum(r[p+"_gap"]>.001 for r in rs)
            info[p+"_cw"] = sum(r[a] and not r[b] for r in rs)
            info[p+"_wc"] = sum(not r[a] and r[b] for r in rs)
            info[p+"_cw_rate"] = info[p+"_cw"]/count(a) if count(a) else None
            info[p+"_wc_rate"] = info[p+"_wc"]/(n-count(a)) if count(a)<n else None
        result.append(info)
    return result


def paired(cases):
    # Pool only menus that genuinely shrink, retain every positive and allow a choice.
    # Preserve repeated WW menus in the task bootstrap by giving them the same group ID.
    panels = defaultdict(lambda: defaultdict(dict))
    for x in cases:
        if x["status"]!="intact" or x["panel"]!="short":
            continue
        panel = (x["split"], "drop_one" if x["arm"]=="drop_one" else "pooled")
        key = (x["group"],x["qid"],x["arm"])
        panels[panel][key][x["model"],x["seed"]] = x
    results = []
    for (split,arm), groups in sorted(panels.items()):
        ids = [x[0] for x in groups]
        contrasts = []
        for a,b in (("D","fixed"),("D","none"),("D","one"),("rival","rival_fixed"),
                    ("rival","D"),("ctx_D","D"),("ctx_B_local","ctx_D")):
            for key in ("C_hit","BC_switch","BC_rank","BF_switch","FC_switch"):
                contrasts.append((a,key,b,key))
        contrasts += [(a,"C_hit",a,"B_hit") for a in NAMES]
        def averages(m,field):
            return np.array([np.mean([item[m,s][field] for s in SEEDS]) for item in groups.values()])
        matrix = np.column_stack([averages(a,x)-averages(b,y) for a,x,b,y in contrasts])
        draws = _bootstrap(ids,matrix)
        lo,hi = np.quantile(100*draws,[.025,.975],axis=0)
        for j,(a,x,b,y) in enumerate(contrasts):
            results.append(dict(split=split,arm=arm,n=len(ids),groups=len(set(ids)),
                                left=a,left_metric=x,right=b,right_metric=y,
                                delta_pp=100*matrix[:,j].mean(),low_pp=lo[j],high_pp=hi[j]))
    return results


def inference(model,b):
    out = model(b)[0][-1]
    assert torch.isfinite(out[b["valid"]]).all()
    return out.numpy()


def replay_check(cases):
    """Different batch widths can move FP32 scores near ties. Audit archived choices."""
    counts = {}
    for split in SPLITS:
        sub = [r for r in cases if r["split"]==split and r["arm"]=="drop_one"]
        d = OLD / "eval" / split
        assert sha(d/"cases.csv") == read(d/"complete.json")["files"]["cases.csv"]
        with (d/"cases.csv").open(encoding="utf8") as f:
            ref = {(r["model"],int(r["seed"]),r["qid"]):r["final"] for r in csv.DictReader(f)}
        for m in ("D","one","ctx_D","ctx_B_local"):
            old = "D_r1" if m=="one" else m
            rows = [r for r in sub if r["model"]==m]
            mismatches = sum(ref[old,r["seed"],r["qid"]] != r["A"] for r in rows)
            counts[f"{split}/{m}"] = dict(n=len(rows),mismatches=mismatches)
    return counts


@torch.inference_mode()
def main(args):
    if not __debug__:
        raise RuntimeError("Integrity checks require Python without -O")
    torch.set_num_threads(1)
    queries,requests = cache()
    ptr = Pointer().eval()
    audit = dict(full_replay_max=0.,full_replay_n=0,
                 source={p.name:sha(p) for p in [DATA/"protocol.json",DATA/"remove.jsonl",SOURCE/"competition.py",
                         SOURCE/"competition_eval.py",HERE/"refinement.py",Path(__file__),
                         *sorted(DATA.glob("menu?.json"))]},
                 seeds=SEEDS, names=NAMES, repetition="5000 cluster bootstrap, seed 20261213",
                 source_hashes={s:sha(DATA/f"{s}.zip") for s in SPLITS})
    if args.cache_only:
        for split in SPLITS:
            bank = load_bank(split,"cpu")
            for _ in batches(bank,queries,requests,ptr,audit):
                pass
        print(audit)
        return
    models,hashes = get_models(args.main)
    audit.update(weights=hashes)
    all_cases = []
    args.out.mkdir(parents=True,exist_ok=False)
    with gzip.open(args.out/"scores.jsonl.gz","xt",encoding="utf-8",compresslevel=3) as archive:
        for split in SPLITS:
            ys = labels(split)
            bank = load_bank(split,"cpu")
            assert set(ys)=={r["qid"] for r in bank.rows}
            for ctx in (False,True):
                current = prefix_bank(bank) if ctx else bank
                for rows,full,shortened in batches(current,queries,requests,ptr,audit,ctx):
                    for (m,seed),net in models.items():
                        if m.startswith("ctx_")!=ctx:
                            continue
                        whole = inference(net,full)
                        for arm,lists,fixed,fresh in shortened:
                            kept = inference(net,fixed)
                            rebuilt = kept if ctx else inference(net,fresh)
                            for j,(row,keep) in enumerate(zip(rows,lists)):
                                k = len(keep)
                                z = whole[j,:len(row["order"])]
                                b = z[fixed["ix"][j,:k].numpy()]
                                f = kept[j,:k]
                                c = rebuilt[j,:k]
                                case = example(split,row,arm,keep,m,seed,ys,z,b,f,c)
                                if m=="ctx_B_local":
                                    assert np.max(np.abs(c-b))<1e-4
                                all_cases.append(case)
                                archive.write(json.dumps(dict(split=split,arm=arm,qid=row["qid"],model=m,
                                                        seed=seed,order=row["order"],keep=keep,
                                                        A=z.tolist(),B=b.tolist(),F=f.tolist(),C=c.tolist()),
                                                     separators=(",",":"),allow_nan=False)+"\n")
            print(split,len(all_cases),flush=True)
    assert len(all_cases)==(545+4*134)*len(models)
    assert audit["full_replay_n"]==545
    audit["old_choice_check"] = replay_check(all_cases)
    summary = summaries(all_cases)
    csv_write(args.out/"cases.csv",all_cases)
    csv_write(args.out/"summary.csv",summary)
    csv_write(args.out/"paired.csv",paired(all_cases))
    audit["files"] = {f.name:sha(f) for f in args.out.iterdir() if f.is_file()}
    dump(args.out/"audit.json",audit)
    for row in summary:
        if row["arm"] in ("pooled","drop_one") and row["status"]=="intact" and row["panel"]=="short":
            print(*[row[k] for k in ("split","arm","model","menu_seed","B_correct","F_correct","C_correct",
                                     "BF_switch","FC_switch","BC_switch","BC_cw","BC_wc","BC_inv")],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=STUDY/"menus")
    parser.add_argument("--main",type=Path,default=STUDY/"main")
    parser.add_argument("--cache-only",action="store_true")
    main(parser.parse_args())
