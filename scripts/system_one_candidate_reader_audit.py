"""Independent, answer-blind CPU replay of published fusion, matched training and measured latency."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch


BASE = Path(__file__).resolve().parents[1]/"results/system_one_candidate_reader_20261203"
METHODS = ("native", "shared", "candidate")
SEEDS = (101, 211, 307)
FIT = BASE/"fit"
ONLINE = BASE/"online"
OUT = BASE/"audit"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def write(path, value):
    if path.suffix == ".jsonl":
        raw = "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in value)
    else:
        raw = json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    raw = raw.encode()
    if path.exists():
        assert path.read_bytes()==raw
    else:
        with path.open("xb") as f:
            f.write(raw)


def state_hash(candidate):
    h=hashlib.sha256()
    for k,v in sorted(candidate.items()):
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def independent_init():
    from system_one_candidate_reader_model import CandidateReader
    import platform

    observed={}
    for seed in SEEDS:
        for branch in METHODS[1:]:
            torch.manual_seed(seed)
            state=CandidateReader(branch).state_dict()
            assert all(x.device.type=="cpu" for x in state.values())
            observed[f"{branch}_s{seed}"]=state_hash(state)
    return dict(torch=str(torch.__version__),system=platform.system(),device="cpu",hashes=observed)


def matched_training(settings):
    setup=read(FIT/"settings.json")
    initial=read(OUT/"training_platform_cpu_initialization.json")
    assert initial["torch"]==setup["torch"] and initial["device"]=="cpu"
    complete = read(FIT/"complete.json")
    assert complete["protocol_sha"] == settings["protocol_sha256"] and sha(FIT/"settings.json") == complete["settings_sha"]
    pairs = []
    for seed in SEEDS:
        variants = []
        batch_orders = []
        inits = []
        for branch in METHODS[1:]:
            name = f"{branch}_s{seed}"
            ck = FIT/"checkpoints"/f"{name}.pt"
            saved = torch.load(ck,map_location="cpu",weights_only=True)
            report = read(FIT/"logs"/f"{name}.json")
            assert sha(ck) == settings["checkpoints"][name] == report["checkpoint_sha"] == complete["models"][name]["checkpoint_sha"]
            assert saved["branch"]==branch and saved["seed"]==seed
            state = saved["weights"]
            assert initial["hashes"][name]==report["initial_sha"] and state_hash(state)==report["final_sha"]
            shapes = {k:list(v.shape) for k,v in state.items()}
            assert sum(v.numel() for v in state.values()) == report["parameter_count"] == settings["params"][branch]
            assert set(shapes) == {f"{k}.weight" for k in ("query","key","value","candidate_projection")}
            assert all(s==[64,2560] for s in shapes.values()) and min(report["first_gradient_l2"].values())>0
            order = [k for epoch in report["epochs"] for k in epoch["realized_batch_sha256"]]
            assert len(order)==report["updates"]==96 and all(e["n"]==144 for e in report["epochs"])
            assert hashlib.sha256(b"".join(bytes.fromhex(k) for k in order)).hexdigest() == report["batch_order_sha"]
            variants.append(shapes)
            batch_orders.append(order)
            inits.append(report["initial_sha"])
        assert variants[0]==variants[1] and batch_orders[0]==batch_orders[1] and inits[0]==inits[1]
        pairs.append(dict(seed=seed,initial_sha=inits[0],matched_batches=len(batch_orders[0]),parameter_shapes=variants[0]))
    return pairs


def fusion(pred):
    reference={}
    for r in pred:
        if r["branch"]=="native":
            key=(r["panel"],r["dataset"],r["qid"])
            assert key not in reference and r["seed"] is None and r["native_logits"]==r["logits"]
            reference[key]=r
    assert len(reference)==68
    checks=Counter()
    unique=set()
    for r in pred:
        key=(r["panel"],r["dataset"],r["qid"])
        tag=(*key,r["branch"],r["seed"])
        assert tag not in unique
        unique.add(tag)
        ref=reference[key]
        assert r["order"]==ref["order"]==list(r["logits"]) and r["native_logits"]==ref["logits"]
        assert r["prediction"]==max(r["order"],key=r["logits"].get)
        assert r["memory_positions"]==[b for a,b in r["evidence_spans"]]*2
        assert r["backbone_shape"]==[1,r["tokens"]] and r["layers"]==[16,24] and r["ids_sha256"]==ref["ids_sha256"]
        if r["branch"]!="native":
            assert r["branch"] in METHODS[1:] and r["seed"] in SEEDS
            assert list(r["fusion_residual"])==r["order"]
            order=r["order"]
            a=np.array([ref["logits"][k] for k in order],np.float32)
            b=np.array([r["fusion_residual"][k] for k in order],np.float32)
            z=np.array([r["logits"][k] for k in order],np.float32)
            assert np.array_equal((a+b).view(np.uint32),z.view(np.uint32))
            attention=np.array(r["attention"])
            assert attention.shape==(4,1 if r["branch"]=="shared" else len(order),len(r["memory_positions"]))
            assert np.all(attention>=0) and np.allclose(attention.sum(-1),1,rtol=0,atol=3e-7)
            checks["fused_rows"]+=1
            checks["fused_option_logits"]+=len(order)
    assert len(pred)==len(unique)==68*7 and checks["fused_rows"]==68*6
    return dict(checks,shared_native_identical=True,fp32_sum_bit_exact=True),reference


def timing_items(data,ref):
    groups=defaultdict(dict)
    slots=defaultdict(list)
    batch4=0
    for r in data:
        batch,method=r["batch"],r["path"]
        assert len(r["items"])==len(r["tokens"])==len(r["logits"])==batch
        assert r["shape"]==[batch,max(r["tokens"])] and method in METHODS and r["rep"] in (0,1,2)
        assert 0<r["prepare_seconds"]<r["seconds"] and r["slot"] in (1,2,3)
        slots[(r["panel"],r["job"],batch,method)].append(r["slot"])
        for item in r["items"]:
            assert (r["panel"],item["dataset"],item["qid"]) in ref
        if batch==4:
            batch4+=1
            continue
        assert batch==1
        key=(r["panel"],r["dataset"],r["items"][0]["qid"])
        assert r["tokens"]==[ref[key]["tokens"]]
        ix=(r["rep"],method)
        assert ix not in groups[key]
        groups[key][ix]=r
    assert batch4==108 and len(data)==720 and len(groups)==68
    assert all(sorted(v)==[1,2,3] for v in slots.values())
    assert all(len(g)==9 for g in groups.values())
    return groups


def raw_stats(a):
    return dict(mean_ms=float(np.mean(a)),p50_ms=float(np.quantile(a,.50)),p95_ms=float(np.quantile(a,.95)))


def summarize(times):
    domains=sorted({r["dataset"] for r in times})
    rng=np.random.default_rng(20261203)
    draws=10000
    boots=np.zeros((draws,len(METHODS)))
    repetitions=np.array([[r[m] for m in METHODS] for r in times])
    assert repetitions.shape==(len(times),3,3)
    per_item=repetitions.mean(-1)
    for domain in domains:
        group=per_item[[r["dataset"]==domain for r in times]]
        # Matched trials are averaged within question before the full item is resampled.
        ix=rng.integers(0,len(group),size=(draws,len(group)))
        boots+=group[ix].sum(1)
    boots/=len(times)
    delta={}
    for ix,name in enumerate(METHODS[:2]):
        estimate=per_item[:,2]-per_item[:,ix]
        ci=np.quantile(boots[:,2]-boots[:,ix],[.025,.975])
        delta[f"candidate_minus_{name}"]=dict(mean_ms=float(estimate.mean()),bootstrap_ci95_ms=ci.tolist(),
            n_questions=len(estimate),faster_items=int(np.sum(estimate<0)),slower_items=int(np.sum(estimate>0)))
    return dict(questions=len(times),n_trials_per_method=len(times)*3,
                request_ms={m:raw_stats(repetitions[:,i].ravel()) for i,m in enumerate(METHODS)},
                three_rep_item_mean_ms={m:raw_stats(per_item[:,i]) for i,m in enumerate(METHODS)},paired=delta)


def main():
    completed=read(ONLINE/"complete.json")
    pc=read(ONLINE/"predictions_complete.json")
    settings=read(ONLINE/"settings.json")
    for name,value in settings["code_sha256"].items():
        assert sha(BASE.parents[1]/"scripts"/name)==value
    assert settings["protocol_sha256"]==sha(BASE.parents[1]/"configs/system_one_candidate_reader_20261203.json")
    for panel,value in settings["inputs"].items():
        assert sha(BASE/"data"/f"dev_{panel}.jsonl")==value
    assert sha(ONLINE/"predictions.jsonl")==pc["predictions_sha256"]==completed["predictions_sha256"]
    assert sha(ONLINE/"timings.jsonl")==completed["timings_sha256"] and completed["benchmark_forwards"]==720
    assert pc["backbone_forwards"]==68 and completed["benchmark_warmup_forwards"]==6
    traininfo=matched_training(settings)
    pred=rows(ONLINE/"predictions.jsonl")
    reconstruction,ref=fusion(pred)
    data=rows(ONLINE/"timings.jsonl")
    groups=timing_items(data,ref)
    predref={(r["panel"],r["dataset"],r["qid"],r["branch"]):r for r in pred if r["seed"] in (None,101)}
    blind=[]
    for (panel,dataset,qid),trials in sorted(groups.items()):
        choice={}
        for method in METHODS:
            values=[]
            for rep in range(3):
                r=trials[rep,method]
                p=predref[panel,dataset,qid,method]
                assert r["logits"]==[[p["logits"][k] for k in p["order"]]]
                values.append(r["seconds"]*1000)
            choice[method]=values
        blind.append(dict(panel=panel,dataset=dataset,qid=qid,**choice))
    sections={}
    for panel in ("primary","archive"):
        sel=[r for r in blind if r["panel"]==panel]
        sections[panel]={"ALL":summarize(sel)}
        for domain in sorted({r["dataset"] for r in sel}):
            sections[panel][domain]=summarize([r for r in sel if r["dataset"]==domain])
    OUT.mkdir(exist_ok=True)
    write(OUT/"singleton_repetitions_ms.jsonl",blind)
    write(OUT/"timing.json",dict(
        conventions="Request quantiles pool the three raw timed repetitions per question. Item distributions first average the repetitions. Paired differences are candidate minus baseline per question. 10000 draws, fixed seed 20261203, stratify by task, resample whole questions, equal question weights, linear percentile CI.",
        sections=sections))
    write(OUT/"verification.json",dict(epoch_matched_pairs=traininfo,reconstruction=reconstruction,
        requests=len(data),singleton_requests=len(blind)*9,batch4_requests=108,all_singleton_timed_logits_match_blind_export=True,
        raw_sequence="Training checkpoints were loaded before prediction. Online main writes blind prediction completion before benchmarking; 6 unmeasured warm-up forwards then three rotated timed rounds, with each method appearing once in each position for every job. Only seed 101 heads remain resident for benchmarking. Source and phase markers are bound by file hashes.",
        reader_work="One fresh joint native sequence per timed request. Extra readers gather evidence within that pass and return candidate logits. No decoder loop, teacher, new tokens or synthetic hints.",
        code_sha=sha(Path(__file__)),online_code_sha=settings["code_sha256"],inputs={str(p.relative_to(BASE)).replace(chr(92),"/"):sha(p) for p in (
            OUT/"training_platform_cpu_initialization.json",FIT/"complete.json",ONLINE/"complete.json",ONLINE/"predictions_complete.json",ONLINE/"settings.json",
            ONLINE/"predictions.jsonl",ONLINE/"timings.jsonl")}))
    print(json.dumps({"reconstruction":reconstruction,"paired":{p:sections[p]["ALL"]["paired"] for p in sections}}))


if __name__ == "__main__":
    if sys.argv[1:]==["--replay-initialization"]:
        print(json.dumps(independent_init(),indent=2))
    else:
        assert len(sys.argv)==1
        main()
