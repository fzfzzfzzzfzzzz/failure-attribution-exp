"""Audit repeated inputs and aligned preference shifts, then optionally replay CI flips in FP32."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


def stream(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def emit(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def aligned_comparison(source, target):
    order = target["order"]
    if len(set(order)) != len(order):
        raise ValueError("duplicate target ID")
    source_map = dict(zip(source["order"], source["logits"], strict=True))
    a = np.asarray([source_map[c] for c in order], dtype=float)
    b = np.asarray(target["logits"], dtype=float)
    if b.shape != a.shape or len(order) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid original or replay scores")
    def top(v):
        return min(i for i,x in zip(order,v) if x==np.max(v))
    old, new = top(a), top(b)
    residual = (b-logsumexp(b)) - (a-logsumexp(a))
    crossed = [order.index(c) for c in (old,new)]
    base_gap = float(a[crossed[0]] - a[crossed[1]])
    new_gap = float(b[crossed[1]] - b[crossed[0]])
    return dict(original_winner=old, target_winner=new, flip=old!=new,
                max_abs_residual=float(np.max(np.abs(residual))),
                max_pair_shift=float(np.ptp(b-a)), raw_max_shift=float(np.max(np.abs(b-a))),
                base_top2_gap=float(np.diff(np.sort(a)[-2:])[0]), target_top2_gap=float(np.diff(np.sort(b)[-2:])[0]),
                original_winning_gap_over_challenger=base_gap, target_winning_gap_over_old=new_gap,
                crossed_pair_shift=base_gap+new_gap)


def diagnose(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    thresholds, repeated, comparisons, summary = {}, [], defaultdict(list), []
    seen = set()
    for path in args.responses:
        for r in stream(path):
            key = (r["dataset"],r["model"],r["qid"],tuple(r["pool"]))
            if key in seen:
                continue
            seen.add(key)
            if r.get("repeat"):
                if r["repeat"]["order"] != r["full"][0]["order"]:
                    raise ValueError("repeat used different menu")
                a = aligned_comparison(r["full"][0],r["repeat"])
                for name in ("seconds","tokens","processed_tokens","forwards"):
                    a["repeat_"+name] = r["repeat"].get(name)
                ds, model, qid, _ = key
                repeated.append(dict(dataset=ds,model=model,qid=qid,condition=r["condition"],**a))
                thresholds[(ds,model)] = max(thresholds.get((ds,model),0.),a["max_pair_shift"])
    write_csv(out/"exact_repeats.csv",repeated)
    seen.clear()
    with (out/"preference_shifts.jsonl").open("w",encoding="utf8") as audit, (out/"ci_flips.jsonl").open("w",encoding="utf8") as flips:
        for path in args.responses:
            for r in stream(path):
                key = (r["dataset"],r["model"],r["qid"],tuple(r["pool"]))
                if key in seen:
                    continue
                seen.add(key)
                ds, model, qid, _ = key
                noise = thresholds.get((ds,model))
                views = [("order",0,i,r["full"][0],m) for i,m in enumerate(r["full"][1:],1)]
                views += [("delete",m["parent"],i,r["full"][m["parent"]],m) for i,m in enumerate(r["deleted"])]
                for kind,parent,idx,src,dst in views:
                    a = aligned_comparison(src,dst)
                    info = dict(dataset=ds,model=model,qid=qid,group=r["group"],split=r["split"],
                                condition=r["condition"],aliases=r.get("aliases",[r["condition"]]),
                                kind=kind,parent_index=parent,target_index=idx,menu_size=len(dst["order"]),
                                noise_max_pair_shift=noise,above_repeat=(a["max_pair_shift"]>noise if noise is not None else None),
                                **a)
                    emit(audit,info)
                    needs_replay = a["flip"] and (noise is None or a["crossed_pair_shift"] > noise)
                    comparisons[(ds,model,r["condition"]=="full",kind)].append((qid,a,needs_replay))
                    if model=="ci" and needs_replay:
                        emit(flips,dict(**info,source_order=src["order"],target_order=dst["order"],
                            pool=r["pool"],evidence_sha256=r["evidence_sha256"]))
    for (ds, model, is_full, kind), rec in sorted(comparisons.items()):
        residual = np.array([a["max_abs_residual"] for _,a,_ in rec])
        max_pair = np.array([a["max_pair_shift"] for _,a,_ in rec])
        flip = [q for q,a,_ in rec if a["flip"]]
        flagged = [q for q,_,flag in rec if flag]
        summary.append(dict(dataset=ds,model=model,scope="original_pools" if is_full else "unique_external_pools",
                       contrast=kind,questions=len({q for q,_,_ in rec}),matched_pairs=len(rec),
                       repeat_max_pair_shift=thresholds.get((ds,model)),flips=len(flip),questions_with_flip=len(set(flip)),
                       flips_over_repeat=len(flagged),questions_with_flip_over_repeat=len(set(flagged)),
                       median_max_abs_log_residual=float(np.median(residual)),p95_max_abs_log_residual=float(np.quantile(residual,.95)),
                       max_abs_log_residual=float(np.max(residual)),max_pair_shift=float(np.max(max_pair))))
    write_csv(out/"numerical_summary.csv",summary)
    print(f"{len(repeated)} exact repeats, {sum(s['flips_over_repeat'] for s in summary if s['model']=='ci')} CI flips eligible for FP32 replay")


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def choose_cases(rows, per_stratum):
    if per_stratum is None:
        return rows
    if per_stratum < 1:
        raise ValueError("--per-stratum must be positive")
    groups = defaultdict(lambda: defaultdict(list))
    def priority(parts):
        data = json.dumps(["choice-fp32-v1",*parts],ensure_ascii=False,separators=(",",":"))
        return hashlib.sha256(data.encode()).hexdigest()
    for r in rows:
        groups[(r["dataset"],r["kind"])][r["qid"]].append(r)
    selected = []
    for stratum, questions in sorted(groups.items()):
        # Cover different questions before adding a second pair from a question.
        qids = sorted(questions,key=lambda q:priority([*stratum,q]))
        for q in qids:
            questions[q].sort(key=lambda x:priority([*stratum,q,x["condition"],x["source_order"],x["target_order"]]))
        ranked = sorted(((j,i,r) for i,q in enumerate(qids) for j,r in enumerate(questions[q])),
                        key=lambda t:t[:2])
        selected.extend(r for _,_,r in ranked[:per_stratum])
    return selected


def completed(path):
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(start)
                break
            rows.append(json.loads(line))
    return rows


def replay(args):
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    all_cases = list(stream(args.flips))
    rows = (choose_cases(all_cases,args.per_stratum) if len(all_cases)>args.cap_after else all_cases)
    case_ids = [dict(dataset=r["dataset"],qid=r["qid"],condition=r["condition"],kind=r["kind"],
                     source_order=r["source_order"],target_order=r["target_order"]) for r in rows]
    manifest = dict(dtype="fp32",fp32_case_seed="choice-fp32-v1",per_dataset_contrast_cap=args.per_stratum,
                    cap_only_above=args.cap_after,
                    flagged=len(all_cases),selected=len(rows),cases=case_ids,inputs_sha256=file_hash(args.inputs),
                    flips_sha256=file_hash(args.flips),diagnostic_sha256=file_hash(__file__),
                    adapter_sha256=file_hash(Path(__file__).with_name("choice_response_models.py")))
    freeze = out/"ci_fp32_manifest.json"
    if freeze.exists() and json.loads(freeze.read_text(encoding="utf8"))!=manifest:
        raise ValueError("existing FP32 replay manifest differs")
    if not freeze.exists():
        freeze.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    inputs = {(r["dataset"],r["qid"]):r for r in stream(args.inputs)}
    output = out/"ci_fp32_pairs.jsonl"
    if output.exists():
        done = completed(output)
        for a,b in zip(done,rows,strict=False):
            if any(a[k]!=b[k] for k in ("dataset","qid","source_order","target_order","condition")):
                raise ValueError("existing replay does not match requested flips")
        if len(done)>len(rows):
            raise ValueError("existing replay exceeds requested flips")
    else:
        done=[]
    if len(done)<len(rows):
        from choice_response_models import open_model
        with open_model("ci",gpu=args.gpu,dtype="fp32",root=args.model_root) as model, output.open("a",encoding="utf8") as f:
            import gc
            import torch
            (out/"ci_fp32_model.json").write_text(json.dumps(model.metadata,ensure_ascii=False,indent=2),encoding="utf8")
            for case in rows[len(done):]:
                row = inputs[(case["dataset"],case["qid"])]
                ev = row["evidence"]
                if hashlib.sha256(ev.encode()).hexdigest()!=case["evidence_sha256"]:
                    raise ValueError("replay evidence mismatch")
                text = {x["id"]:x["text"] for x in row["candidates"]}
                menu = {c:text[c] for c in case["pool"]}
                params = dict(instruction=row["instruction"],question_id=row["question_id"])
                def infer(order):
                    result = model.score(ev,{c:menu[c] for c in order},**params)
                    return dict(**{k:v for k,v in result.items() if k!="logits"},
                                order=order,logits=[result["logits"][c] for c in order])
                checked = dict(**case, fp32_status="complete")
                try:
                    with model.pool(ev,menu,**params):
                        a = infer(case["source_order"])
                        b = infer(case["target_order"])
                    checked.update(fp32=aligned_comparison(a,b),fp32_source=a,fp32_target=b)
                except torch.OutOfMemoryError as exc:
                    checked.update(fp32_status="out_of_memory",fp32_error=str(exc))
                if checked["fp32_status"]=="out_of_memory":
                    gc.collect()
                    torch.cuda.empty_cache()
                    # Full trajectories remain fixed. Per-candidate passes are
                    # only a secondary check, never counted as a full-menu replay.
                    if case["dataset"]=="Who&When":
                        try:
                            checked["single_candidate_branches"] = [
                                infer([c]) for c in (case["original_winner"],case["target_winner"])]
                        except torch.OutOfMemoryError as exc:
                            checked["single_candidate_error"] = str(exc)
                        gc.collect()
                        torch.cuda.empty_cache()
                emit(f,checked)
                done.append(checked)
                f.flush()
    verified = [r for r in done if r["fp32_status"]=="complete"]
    def strata_counts(items):
        counts=defaultdict(int)
        for r in items:
            counts[r["dataset"]+" / "+r["kind"]]+=1
        return dict(counts)
    results=dict(flagged=len(all_cases),selected=len(rows),tested=len(verified),oom=len(done)-len(verified),
                 flagged_by_stratum=strata_counts(all_cases),selected_by_stratum=strata_counts(rows),
                 tested_by_stratum=strata_counts(verified),
                 flips_persist=sum(x["fp32"]["flip"] for x in verified),
                 same_crossed_winners=sum(x["fp32"]["flip"] and
                 x["fp32"]["original_winner"]==x["original_winner"] and
                 x["fp32"]["target_winner"]==x["target_winner"] for x in verified),
                 max_fp32_pair_shift=max((x["fp32"]["max_pair_shift"] for x in verified),default=None))
    (out/"ci_fp32_summary.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="action",required=True)
    d=cmd.add_parser("diagnose")
    d.add_argument("--responses",nargs="+",type=Path,required=True)
    d.add_argument("--out",type=Path,required=True)
    r=cmd.add_parser("replay")
    r.add_argument("--flips",type=Path,required=True)
    r.add_argument("--inputs",type=Path,required=True)
    r.add_argument("--out",type=Path,required=True)
    r.add_argument("--gpu",type=int,default=0)
    r.add_argument("--model-root",type=Path)
    r.add_argument("--cap-after",type=int,default=48,help="replay all pairs up to this count")
    r.add_argument("--per-stratum",type=int,default=8,help="cap per dataset × order/deletion contrast above threshold; fixed hash, distinct questions first")
    args=parser.parse_args()
    if args.action=="diagnose":
        diagnose(args)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        # GPU replay runs on Linux. Serialize writers to this particular result.
        import fcntl
        with (args.out/"ci_fp32.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            replay(args)
