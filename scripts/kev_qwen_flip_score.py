"""Score candidate-removal effects on shared options and on retained winners."""
from collections import Counter
import hashlib
from itertools import combinations
import math
import string

from kev_recursive_train_run import ROOT
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from qwen_base_candidate_flip import render

RUN = ROOT/"results/kev_qwen_flip_20261128"
EVAL = RUN/"evaluation"
QWEN = RUN/"qwen/predictions.jsonl"
GOLD = ROOT/"results/kev_unfinetuned_dev/evaluation/dev_labels.jsonl"
MODELS = ("kev","forward","reverse")


def index(path, fields):
    data = {}
    for row in read_jsonl(path):
        key = tuple(row[k] for k in fields)
        if key in data:
            raise ValueError(f"Repeated {key} in {path}")
        data[key] = row
    return data


def direction(a, b):
    return (a>b)-(a<b)


def winners(scores):
    high = max(scores.values())
    return [k for k,v in scores.items() if v==high]


def validate_qwen(case, row):
    subset = case[row["menu"]+"_criteria"]
    ids = list(case["full_criteria"])
    letters = string.ascii_uppercase[:len(ids)]
    codes = dict(zip(ids,letters if row["mapping"]=="forward" else letters[::-1]))
    if codes != row["step_to_code"] or hashlib.sha256(render(case,row["menu"],codes).encode()).hexdigest()!=row["prompt_sha256"]:
        raise ValueError(f"Different raw Qwen prompt at {case['trace_id']}")
    p, z = row["probabilities"], row["logits"]
    if list(subset)!=list(z) or list(subset)!=list(p) or row["choice"] not in winners(z):
        raise ValueError("Unexpected answer, option order or eligibility")
    if set(subset)!=set(row["native_token_ids"]) or len(set(row["native_token_ids"].values()))!=len(subset):
        raise ValueError("Codes do not point to one distinct vocabulary entry per option")
    biggest = max(z.values())
    norm = sum(math.exp(v-biggest) for v in z.values())
    for sid in subset:
        if not (math.isfinite(z[sid]) and abs(math.exp(z[sid]-biggest)/norm-p[sid])<1e-5):
            raise ValueError("Inconsistent reported logits and probabilities")


def classify(full_scores, small_scores):
    bigwin, smallwin = winners(full_scores), winners(small_scores)
    pairs = {}
    for a,b in combinations(small_scores,2):
        pre = direction(full_scores[a],full_scores[b])
        post = direction(small_scores[a],small_scores[b])
        pairs[a+"|"+b] = dict(before=pre, after=post, reversed=pre*post<0, tied=pre*post==0)
    retained = len(bigwin)==1 and bigwin[0] in small_scores
    return dict(full_winners=bigwin, small_winners=smallwin, unique_initial_retained=retained,
                retained_comparable=retained and len(smallwin)==1,
                retained_flip=retained and len(smallwin)==1 and bigwin!=smallwin, pairs=pairs)


def aggregate(records, name):
    data = [r["models"][name] for r in records]
    pairs = [p for row in data for p in row["pairs"].values()]
    kflip = [r for r in records if r["models"]["kev"]["retained_flip"]]
    by_name = [r for r in records if r["models"][name]["retained_flip"]]
    both = [r for r in kflip if r["models"][name]["retained_flip"]]
    same_switch = [r for r in both if all(r["models"]["kev"][f] == r["models"][name][f] for f in ("full_winners","small_winners"))]
    comparable_in_both = [r for r in records if r["models"]["kev"]["retained_comparable"] and r["models"][name]["retained_comparable"]]
    return dict(n=len(records), winner_full_ties=sum(len(r["full_winners"])>1 for r in data),
                winner_reduced_ties=sum(len(r["small_winners"])>1 for r in data),
                unique_full_winner_retained=sum(r["unique_initial_retained"] for r in data),
                retained_comparable=sum(r["retained_comparable"] for r in data),
                retained_flips=len(by_name),shared_pairs=len(pairs),ties_either=sum(p["tied"] for p in pairs),
                strict_pair_reversals=sum(p["reversed"] for p in pairs),
                traces_with_strict_reversal=sum(any(p["reversed"] for p in r["pairs"].values()) for r in data),
                traces_comparable_retained_in_both=len(comparable_in_both),
                shared_retained_flip_traces_plus_kev=len(both), identical_winner_switch_plus_kev=len(same_switch),
                kev_reversal_pairs_also_reversed=sum(p["reversed"] and r["models"]["kev"]["pairs"][pair]["reversed"]
                                                     for r in records for pair,p in r["models"][name]["pairs"].items()),
                kev_reversal_pairs_also_reversed_same_direction=sum(
                    p["reversed"] and r["models"]["kev"]["pairs"][pair]["reversed"]
                    and p["before"]==r["models"]["kev"]["pairs"][pair]["before"]
                    for r in records for pair,p in r["models"][name]["pairs"].items()))


def error_inspection(tid, r, source, outputs):
    a, b = source["full_choice"], source["reduced_choice"]
    choices = {}
    for m in MODELS:
        if m=="kev":
            logits = [{i:math.log(v) for i,v in source[k].items() if v>0} for k in ("full_probs","reduced_probs")]
            probabilities = [source[k] for k in ("full_probs","reduced_probs")]
        else:
            qr = [outputs[(tid,m,menu)] for menu in ("full","reduced")]
            logits = [v["logits"] for v in qr]
            probabilities = [v["probabilities"] for v in qr]
        lodds = [z[a]-z[b] for z in logits]
        choices[m] = dict(full_winners=r["models"][m]["full_winners"], reduced_winners=r["models"][m]["small_winners"],
                          full_p={i:probabilities[0][i] for i in (a,b)}, reduced_p={i:probabilities[1][i] for i in (a,b)},
                          log_odds_full=lodds[0],log_odds_reduced=lodds[1],
                          odds_full=math.exp(lodds[0]),odds_reduced=math.exp(lodds[1]),
                          same_direction_reversal=lodds[0]>0 and lodds[1]<0,
                          opposite_direction_reversal=lodds[0]<0 and lodds[1]>0)
    return dict(trace_id=tid,kev_initial_step=a,kev_final_step=b,strict_gold_steps=r["strict_gold_steps"],models=choices)


def main():
    freeze = read_json(RUN/"freeze.json")
    assert sha256_file(RUN/"public_cases.jsonl")==freeze["public_sha256"]
    assert sha256_file(RUN/"kev_reference.jsonl")==freeze["reference_sha256"]
    public = index(RUN/"public_cases.jsonl",("trace_id",))
    kev = index(RUN/"kev_reference.jsonl",("trace_id",))
    qwen = index(QWEN,("trace_id","mapping","menu"))
    gold = index(GOLD,("trace_id",))
    assert len(qwen)==len(public)*4 and public.keys()==kev.keys() and public.keys()<=gold.keys()
    records, errors = [], []
    for (tid,),case in public.items():
        src = kev[(tid,)]
        models = {"kev":classify(src["full_probs"],src["reduced_probs"])}
        for m in MODELS[1:]:
            full, reduced = [qwen[(tid,m,arm)] for arm in ("full","reduced")]
            for s in (full,reduced):
                validate_qwen(case,s)
            assert all(full["native_token_ids"][sid]==idx for sid,idx in reduced["native_token_ids"].items())
            models[m] = classify(full["logits"],reduced["logits"])
        labels = gold[(tid,)]["gold_steps"]
        row = dict(trace_id=tid, strict_gold_steps=labels,models=models)
        records.append(row)
        if src["full_choice"] in labels and src["reduced_choice"] not in labels and models["kev"]["retained_flip"]:
            errors.append(error_inspection(tid,row,src,qwen))
    all_pairs = [(r["trace_id"],k,{m:r["models"][m]["pairs"][k] for m in MODELS})
                 for r in records for k in r["models"]["kev"]["pairs"]]
    strict_sets = {m:{(t,k) for t,k,p in all_pairs if p[m]["reversed"]} for m in MODELS}
    oriented = lambda names: sum(all(p[m]["reversed"] for m in names) and len({p[m]["before"] for m in names})==1
                                 for t,k,p in all_pairs)
    tie_free = [p for _,_,p in all_pairs if not (p["forward"]["tied"] or p["reverse"]["tied"])]
    overlap = dict(qwen_both_mappings=len(strict_sets["forward"] & strict_sets["reverse"]),
                   qwen_either_mapping=len(strict_sets["forward"] | strict_sets["reverse"]),
                   qwen_both_and_kev=len(set.intersection(*strict_sets.values())),
                   qwen_either_and_kev=len(strict_sets["kev"] & (strict_sets["forward"] | strict_sets["reverse"])),
                   qwen_both_same_direction=oriented(MODELS[1:]), all_three_same_direction=oriented(MODELS),
                   qwen_no_ties_in_either_mapping=len(tie_free),
                   qwen_before_preference_agrees_on_tie_free_pairs=sum(p["forward"]["before"]==p["reverse"]["before"] for p in tie_free),
                   qwen_after_preference_agrees_on_tie_free_pairs=sum(p["forward"]["after"]==p["reverse"]["after"] for p in tie_free))
    groups = {"all":records, "two_remaining":[r for r in records if len(r["models"]["kev"]["pairs"])==1],
              "three_remaining":[r for r in records if len(r["models"]["kev"]["pairs"])==3]}
    output = dict(population=len(public), qwen_rows=len(qwen), denominator="Each shared pair is oriented by chronological step order. "
                  "Strict reversal requires opposite, nonzero signs on the identical two options across menus. "
                  "Ties are reported separately. Winner retention requires an initially unique winner; "
                  "a retained candidate and a unique reduced winner are required to score a winner flip.",
                  group={g:{m:aggregate(rs,m) for m in MODELS} for g,rs in groups.items()},
                  pair_overlap=overlap,gaia_0131=next(r for r in errors if r["trace_id"]=="gaia_magentic-one_0131"),
                  kev_correct_to_wrong_with_winner_retained=errors,
                  same_direction_on_eight_by_mapping={m:sum(r["models"][m]["same_direction_reversal"] for r in errors) for m in MODELS},
                  sha256=dict(public=freeze["public_sha256"],kev_reference=freeze["reference_sha256"],
                              qwen_predictions=sha256_file(QWEN),development_gold=sha256_file(GOLD),scorer=sha256_file(__file__)))
    baseline = output["group"]["all"]["kev"]
    assert baseline["strict_pair_reversals"]==freeze["kev"]["all"]["strict_pair_reversals"]
    assert baseline["retained_flips"]==freeze["kev"]["all"]["retained_winner_flips"]
    assert len(errors)==8
    EVAL.mkdir(parents=True,exist_ok=True)
    write_jsonl(EVAL/"behavior_paired.jsonl",records)
    write_json(EVAL/"behavior.json",output)
    print({m:output["group"]["all"][m] for m in MODELS[1:]})
    print(overlap)


if __name__=="__main__":
    main()
