"""Frozen question-level rankings from content-preserving native KEV interventions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax
from scipy.stats import rankdata

from choice_response_analysis import digest
from kev4b_probability_model import fit_listwise, fit_temp, gap
from kev4b_probability_pairs import ci, resample
from kev4b_signal_challenge import json_bytes
from kev4b_signal_design import dump, frozen, read, rowkey, signature


OUT = Path(__file__).resolve().parents[1] / "results/kev4b_invariance_20261202"
DEST = OUT / "rank"
IDS = list("ABCDE")
SOURCES = {"AQuA-RAT": "AQuA-RAT", "CommonsenseQA": "CommonsenseQA", "ExactMath5": "AQuA-RAT"}
NEUTRAL = ["word1", "word2", "word3", "format1", "format2"]
SHAMS = ["sham_pro", "sham_con"]
FOCUSED = [s + "_" + c for s in ("pro", "con") for c in IDS]
VIEWS = ["original", *NEUTRAL, *SHAMS, *FOCUSED]
BASE = ("log_p", "rank", "margin")
FOCUS_MEAN = BASE + ("focus_logmean",)
MATCHED = BASE + ("focus_logmean", "sham_logmean")
SELF = ("other_logmean", "pro_own_other_odds", "con_own_other_odds",
        "pro_own_sham_odds", "con_own_sham_odds")
VAR = ("other_sd", "other_strict_wins", "other_fall", "mean_abs_own_response")
ARMS = {
    "base": BASE,
    "original_capacity": BASE + ("p", "p2", "p3", "sqrt_p", "abs_margin", "entropy_x_p", "odds", "rank2",
                                 "margin2", "margin3", "odds2", "nonlinear_odds", "top", "runner"),
    "neutral_model": BASE + ("neutral_logmean",),
    "neutral_stability": BASE + ("neutral_logmean", "neutral_sd", "neutral_strict_wins"),
    "focus_mean_model": FOCUS_MEAN,
    "matched_mean": MATCHED,
    "focus_response": MATCHED + SELF,
    "focus_stability": MATCHED + SELF + VAR,
    "all_means": MATCHED + ("neutral_logmean",),
    "all_features": MATCHED + ("neutral_logmean",) + SELF + VAR + ("neutral_sd", "neutral_strict_wins"),
}
DIRECT = ("original", "neutral_mean", "sham_mean", "focus_mean", "other_mean",
          "other_min", "all_mean", "own_mean")
ELIGIBLE = ("T_neutral_mean", "T_focus_mean", "T_other_mean", "T_all_mean", "neutral_model",
            "focus_mean_model", "focus_response", "focus_stability", "all_means", "all_features")
COMPARE = [
    ("T_original", "original"), ("T_neutral_mean", "T_original"), ("T_sham_mean", "T_original"),
    ("T_focus_mean", "T_original"), ("T_other_mean", "T_original"), ("T_other_mean", "T_focus_mean"),
    ("T_other_min", "T_other_mean"), ("T_own_mean", "T_other_mean"), ("T_all_mean", "T_original"),
    ("base", "T_original"), ("original_capacity", "base"), ("neutral_model", "base"),
    ("neutral_stability", "neutral_model"), ("focus_mean_model", "base"), ("matched_mean", "focus_mean_model"),
    ("focus_response", "matched_mean"), ("focus_stability", "focus_response"),
    ("all_features", "all_means"), ("all_features", "original_capacity"),
    ("all_features", "T_all_mean"), ("all_features", "base"), ("primary", "original"),
    ("primary", "T_original"), ("primary", "base"), ("primary", "original_capacity"),
    ("primary", "T_focus_mean"), ("primary", "T_all_mean"),
]


def key_table(path):
    result = {}
    for row in read(path):
        key = rowkey(row)
        if key in result or len(row["gold"]) != 1 or row["gold"][0] not in IDS:
            raise ValueError(f"Invalid gold row {key}")
        result[key] = row["gold"][0]
    return result


def mean_logp(p):
    return np.log(np.maximum(p.mean(axis=0), 1e-300))


def represent(row):
    if row["pool"] != IDS or set(row["views"]) != set(VIEWS):
        raise ValueError(f"Unexpected candidate or probe coverage at {rowkey(row)}")
    z = []
    for name in VIEWS:
        v = row["views"][name]
        if isinstance(v, dict):
            for field in ("order", "display"):
                if field in v and v[field] != IDS:
                    raise ValueError(f"Candidate mapping changed at {rowkey(row)}/{name}")
            v = v["logits"]
        z.append(v)
    z = np.asarray(z, dtype=float)
    if z.shape != (18, 5) or not np.isfinite(z).all():
        raise ValueError(f"Missing or nonfinite native logits at {rowkey(row)}")
    p = softmax(z, axis=1)
    odds = np.stack([z[:, k] - logsumexp(np.delete(z, k, axis=1), axis=1) for k in range(5)], axis=1)
    margin = gap(z)
    rank = rankdata(-z[0], method="average")
    native = p[0]
    nm, sm, fm = p[1:6], p[6:8], p[8:]
    # Eight other-target probes per given candidate: four pro and four con.
    focus = fm.reshape(2, 5, 5)
    focus_odds = odds[8:].reshape(2, 5, 5)
    f_gaps = margin[8:].reshape(2, 5, 5)
    other = np.stack([focus[:, np.arange(5) != i, i] for i in range(5)], axis=-1)
    o_gaps = np.stack([f_gaps[:, np.arange(5) != i, i] for i in range(5)], axis=-1)
    o_odds = np.stack([focus_odds[:, np.arange(5) != i, i] for i in range(5)], axis=-1)
    own = focus.diagonal(axis1=1, axis2=2)
    own_odds = focus_odds.diagonal(axis1=1, axis2=2)
    delta = own_odds - o_odds.mean(axis=1)
    flat = other.reshape(8, 5)
    entropy = -np.dot(native, log_softmax(z[0]))
    f = dict(log_p=log_softmax(z[0]), rank=rank, margin=margin[0], p=native, p2=native**2, p3=native**3, sqrt_p=np.sqrt(native),
             abs_margin=abs(margin[0]), entropy_x_p=entropy*native, odds=odds[0], rank2=rank**2,
             margin2=margin[0]**2, margin3=margin[0]**3, odds2=odds[0]**2, nonlinear_odds=np.tanh(odds[0]),
             top=(rank == 1), runner=(rank == 2), neutral_logmean=mean_logp(nm), neutral_sd=nm.std(axis=0),
             neutral_strict_wins=(margin[1:6]>0).mean(axis=0), focus_logmean=mean_logp(fm),
             sham_logmean=mean_logp(sm), other_logmean=mean_logp(flat),
             pro_own_other_odds=delta[0], con_own_other_odds=delta[1],
             pro_own_sham_odds=own_odds[0]-odds[6], con_own_sham_odds=own_odds[1]-odds[7],
             mean_abs_own_response=abs(delta).mean(axis=0), other_sd=flat.std(axis=0),
             other_strict_wins=(o_gaps>0).mean(axis=(0,1)), other_fall=(flat<native).mean(axis=0))
    unscaled = dict(original=native, neutral_mean=nm.mean(axis=0), sham_mean=sm.mean(axis=0),
                    focus_mean=fm.mean(axis=0), other_mean=flat.mean(axis=0), other_min=flat.min(axis=0),
                    own_mean=own.mean(axis=0), all_mean=p.mean(axis=0))
    direct = {k: np.maximum(v, 1e-300)/np.maximum(v, 1e-300).sum() for k,v in unscaled.items()}
    return {k:row[k] for k in ("dataset", "qid", "group", "split", "source_split", "pool")} | {
        "features":f, "direct":direct}


def design(rows, arm):
    x = np.stack([np.column_stack([r["features"][k] for k in ARMS[arm]]) for r in rows])
    return x - x.mean(axis=1, keepdims=True)


def fit(rows, keys):
    y = np.array([IDS.index(keys[rowkey(r)]) for r in rows])
    return {"listwise": {m:fit_listwise(design(rows, m), y) for m in ARMS},
            "temperature": {m:fit_temp(np.stack([r["direct"][m] for r in rows]), y) for m in DIRECT}}


def predict(rows, params):
    probs = {m:np.stack([r["direct"][m] for r in rows]) for m in DIRECT}
    for m in DIRECT:
        probs["T_" + m] = softmax(np.log(probs[m])/params["temperature"][m], axis=1)
    for m, par in params["listwise"].items():
        probs[m] = softmax((design(rows, m)/par["scale"]) @ par["w"], axis=1)
    return [{k:r[k] for k in ("dataset", "qid", "group", "split", "source_split", "pool")} |
            {"probs":{m:p[i].tolist() for m,p in probs.items()}} for i,r in enumerate(rows)]


def scores(rows, keys):
    y = np.array([IDS.index(keys[rowkey(r)]) for r in rows])
    result = {}
    for m in rows[0]["probs"]:
        p = np.stack([r["probs"][m] for r in rows])
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1),1):
            raise ValueError(f"Invalid predictions: {m}")
        result[m] = dict(accuracy=(p.argmax(axis=1)==y).astype(int),
                         nll=-np.log(np.maximum(p[np.arange(len(y)), y],1e-300)),
                         brier=np.square(p-np.eye(5)[y]).sum(axis=1))
    return result


def evaluate(rows, keys, with_intervals):
    sc = scores(rows, keys)
    metrics = {m:{k:float(v.mean()) for k,v in vals.items()} | {"correct":int(vals["accuracy"].sum())}
               for m,vals in sc.items()}
    out = {"n":len(rows), "methods":metrics}
    if not with_intervals:
        return out
    ix = resample(rows)
    out["contrasts"] = {}
    for m,ref in COMPARE:
        a,b = sc[m],sc[ref]
        delta = a["accuracy"] - b["accuracy"]
        changed = sum(np.argmax(q["probs"][m]) != np.argmax(q["probs"][ref]) for q in rows)
        out["contrasts"][f"{m} minus {ref}"] = {
            **{k:ci(a[k]-b[k],ix) for k in a},"rescued":int((delta>0).sum()),
            "harmed":int((delta<0).sum()),"changed":int(changed)}
    return out


def historical(rows, keys):
    result = []
    for source in sorted({r["source_split"] for r in rows}):
        ordered = sorted((r for r in rows if r["source_split"] == source),
                         key=lambda r:signature("invariance-historic-ranker-v1",r["dataset"],r["group"]))
        result.extend((i%5,r) for i,r in enumerate(ordered))
    out = []
    for fold in range(5):
        training = [r for i,r in result if i != fold]
        held = [r for i,r in result if i == fold]
        out.extend(p | {"fold":fold} for p in predict(held, fit(training, keys)))
    return out


def select(all_oof, keys):
    scorecard = {}
    for m in ELIGIBLE:
        diffs, losses = [], []
        fold_nets = np.zeros(5,dtype=int)
        for ds,rs in all_oof.items():
            subset = [r | {"probs":{k:r["probs"][k] for k in [m,"T_original"]}} for r in rs]
            s = scores(subset,keys)
            d = s[m]["accuracy"] - s["T_original"]["accuracy"]
            diffs.append(int(d.sum()))
            losses.append(float(np.mean(s[m]["nll"]-s["T_original"]["nll"])))
            f = np.array([r["fold"] for r in rs])
            fold_nets += np.array([d[f==i].sum() for i in range(5)])
        scorecard[m] = dict(task_order=list(all_oof), task_correct_gain=diffs, fold_net=fold_nets.tolist(),
                            pooled_correct_gain=sum(diffs), equal_task_delta_nll=float(np.mean(losses)),
                            qualifies=bool((fold_nets>0).sum()>=3 and min(diffs)>=-2 and sum(diffs)>0))
    eligible = [m for m in ELIGIBLE if scorecard[m]["qualifies"]]
    choice = (min(eligible,key=lambda m:(-scorecard[m]["pooled_correct_gain"],scorecard[m]["equal_task_delta_nll"],
                                         ELIGIBLE.index(m))) if eligible else "T_other_mean")
    return {"primary":choice, "fold_screen_passed":bool(eligible), "scorecard":scorecard}


def plan():
    DEST.mkdir(parents=True,exist_ok=True)
    frozen(DEST/"plan.json",json_bytes({
        "code_sha256": digest(Path(__file__)), "expected_views":VIEWS, "candidate_features":ARMS,
        "direct_methods":DIRECT, "eligible":ELIGIBLE, "contrasts":COMPARE,
        "primary":"Select exactly one shared method identity on historical five-fold cross-fits of 212 math and 212 commonsense questions. Candidate must improve pooled correct count, gain in >=3 of 5 pooled folds, and lose <=2 questions within each task. Maximize total correct gain, break ties by smaller mean per-task delta NLL then prelisted order. If none qualify, use fixed T_other_mean and mark exploratory development failure. Refit parameters on historical questions only; fresh natural and exact generated sources are scored separately.",
        "fixed_rule":"T_other_mean: for each candidate c average its probability on eight probes that mention opponents, normalize five such averages and select the largest. Historical scalar temperature affects calibration only.",
        "definition":"All candidate features use five-choice vectors under unchanged semantic content. Candidate-specific log odds = its logit minus logsumexp of the remaining four. Own-minus-other = named candidate response minus mean of four same-frame competitor-named responses. Own-minus-sham uses the generic same-frame response. Strict win requires positive logit gap over every other candidate, with ties counted zero. Other_fall counts eight probes where p_i < original p_i.",
        "capacity_control":"original_capacity uses 17 candidate columns as in all_features, all from original logits/probabilities (finite transformations), to distinguish feature count from perturbation evidence.",
        "fit":"Per-source question-centered listwise softmax, shared coefficients, old RMS scales, L2=.1. Direct arms also reported with a single positive scalar temperature learned on old questions. ExactMath5 uses AQuA parameters without fitting.",
        "inference":"The CLI select-answers takes only a bundle JSONL file and frozen fitted model. It emits option IDs, probability vectors, original IDs and model source, and neither loads nor requires gold labels.",
        "evaluation":"Freeze one policy & scores before joining new labels; report paired top-one rescues, harms, NLL and five-class Brier. 10000 percentile bootstraps of original question stratified by the prespecified split. Exact generated items may share templates, so its question intervals condition on the template mix. Unadjusted secondary contrasts."
    }))


def verify_unique(rows):
    if len(set(map(rowkey,rows)))!=len(rows) or len({(r["dataset"],r["group"]) for r in rows})!=len(rows):
        raise ValueError("Repeated question or group")


def make_outputs(rows, fitted):
    predictions = []
    for ds in sorted({r["dataset"] for r in rows}):
        src = SOURCES[ds]
        pool = [r for r in rows if r["dataset"]==ds]
        for r in predict(pool,fitted["params"][src]):
            r["probs"]["primary"] = r["probs"][fitted["selection"]["primary"]]
            predictions.append(r)
    return predictions


def compact(predictions, fitted):
    for r in predictions:
        p = r["probs"]["primary"]
        yield {"dataset":r["dataset"],"qid":r["qid"],"choice":IDS[np.argmax(p)],"probabilities":dict(zip(IDS,p)),
               "original_choice":IDS[np.argmax(r["probs"]["original"])],"ranker":fitted["selection"]["primary"],
               "training_source":SOURCES[r["dataset"]]}


def main(args):
    model = DEST/"fitted.json"
    if args.action == "select-answers":
        spec = json.loads((args.model or model).read_bytes())
        rows = [represent(q) for q in read(args.input)]
        verify_unique(rows)
        result = dump(list(compact(make_outputs(rows,spec),spec)))
        if args.output:
            args.output.write_bytes(result)
        else:
            import sys
            sys.stdout.buffer.write(result)
        return
    plan()
    if args.action == "plan":
        return
    if args.action == "fit":
        rows = [represent(q) for q in read(OUT/"old_bundles.jsonl")]
        verify_unique(rows)
        keys = key_table(OUT/"old_labels.jsonl")
        if set(map(rowkey,rows))!=set(keys) or Counter(r["dataset"] for r in rows)!={"AQuA-RAT":212,"CommonsenseQA":212}:
            raise ValueError("Unexpected historical set")
        params, oof = {}, {}
        for ds in sorted(set(SOURCES.values())):
            subset = [r for r in rows if r["dataset"]==ds]
            oof[ds] = historical(subset,keys)
            params[ds] = fit(subset,keys)
        selection = select(oof,keys)
        spec = {"selection":selection,"params":params,"old_sha256":digest(OUT/"old_bundles.jsonl"),
                "gold_sha256":digest(OUT/"old_labels.jsonl"),"plan_sha256":digest(DEST/"plan.json")}
        frozen(model,json_bytes(spec))
        frozen(DEST/"historical_oof.json",json_bytes({ds:evaluate(rs,keys,False) for ds,rs in oof.items()}))
        frozen(DEST/"selection.json",json_bytes(selection))
        print("primary",selection["primary"],"passed",selection["fold_screen_passed"],flush=True)
        return
    if args.action == "predict":
        rows = [represent(q) for q in read(OUT/"new_bundles.jsonl")]
        verify_unique(rows)
        old = read(OUT/"old_inputs.jsonl")
        if set(map(rowkey,old))&set(map(rowkey,rows)) or {q["group"] for q in old}&{q["group"] for q in rows}:
            raise ValueError("Question overlap between training and blind prediction")
        spec = json.loads(model.read_bytes())
        predictions = make_outputs(rows,spec)
        frozen(DEST/"blind.jsonl",dump(predictions))
        frozen(DEST/"choices.jsonl",dump(list(compact(predictions,spec))))
        frozen(DEST/"blind_manifest.json",json_bytes({"n":len(rows),"model_sha256":digest(model),
            "bundles_sha256":digest(OUT/"new_bundles.jsonl"),"predictions_sha256":digest(DEST/"blind.jsonl"),
            "choices_sha256":digest(DEST/"choices.jsonl"),"source_sha256":digest(Path(__file__))}))
        return
    manifest = json.loads((DEST/"blind_manifest.json").read_bytes())
    if any(digest(path)!=manifest[key] for path,key in [(model,"model_sha256"),(DEST/"blind.jsonl","predictions_sha256"),
            (DEST/"choices.jsonl","choices_sha256"),(OUT/"new_bundles.jsonl","bundles_sha256")]):
        raise ValueError("Frozen input or model changed")
    keys = key_table(OUT/"new_labels.jsonl")
    rows = read(DEST/"blind.jsonl")
    if set(map(rowkey,rows))!=set(keys):
        raise ValueError("Fresh key coverage differs from blind predictions")
    result = defaultdict(dict)
    for ds in sorted({r["dataset"] for r in rows}):
        cohort = [r for r in rows if r["dataset"]==ds]
        result[ds]["all"] = evaluate(cohort,keys,True)
        for sp in sorted({r["split"] for r in cohort}):
            result[ds][sp] = evaluate([r for r in cohort if r["split"]==sp],keys,True)
    frozen(DEST/"summary.json",json_bytes(result))
    print("scored",len(rows),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    for name in ("plan","fit","predict","evaluate"):
        sub.add_parser(name)
    public=sub.add_parser("select-answers",help="Apply the frozen ranking without any label file")
    public.add_argument("--input",type=Path,required=True)
    public.add_argument("--model",type=Path)
    public.add_argument("--output",type=Path)
    main(ap.parse_args())
