"""Freeze the complete held-out native panel and score four released decision checkpoints."""
import argparse
from collections import Counter, defaultdict
import json
import re
import unicodedata

import numpy as np

from audit_system_one_training_overlap import Audit, kev_file, lines, norm
from system_one_followup_common import DATA, PREVIOUS, RESULT, ROOT, SEED, rows, save_json, sha, stratified_samples, verified_run
from system_one_math_leaderboard import write_csv
from system_one_math_models import RELEASES

PANEL = DATA/"native_holdout.jsonl"
MANIFEST = DATA/"native_manifest.json"
MODELS = {"clef":"clef27","clef-flash":"clef_flash","kev-27b":"kev27","kev-9b":"kev9"}
COMPARISONS = [("clef","clef-flash"),("kev-27b","kev-9b"),("clef","kev-27b"),("clef-flash","kev-9b")]
EXPECTED = {"AQuA-RAT":214,"MMLU-Pro-Math":224,"MMLU-abstract_algebra":66,"MMLU-college_mathematics":68,
            "MMLU-elementary_mathematics":224,"MMLU-high_school_mathematics":224,"MMLU-high_school_statistics":183,
            "MathQA":224,"SAT-Math":164,"TAL-SCQ5K-EN":224}


def stem(r):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFC",r["question"]).casefold())


class HoldoutAudit(Audit):
    def __init__(self, items):
        self.refs = defaultdict(list)
        for item in items:
            self.refs[norm(item["question"])].append(item)
        self.records = []


def provenance(items):
    audit=HoldoutAudit(items)
    old_file=ROOT/"results/system_one_math_20261203/diagnostics/training_overlap.json"
    parts=json.loads(old_file.read_bytes())["partitions"]
    for part in parts:
        if not part["name"].startswith("Kev "):
            continue
        path,url,digest=kev_file(part["name"][4:]+".jsonl")
        if digest != part["sha256"]:
            raise ValueError(f"Archive revision changed for {path}")
        audit.scan(part["name"],part["role"],url,lines(path),"kev",digest)
    exclusions=defaultdict(set)
    for part in audit.records:
        for hit in part["hits"]:
            if hit["match"] in ("ordered","reordered") or hit["shared_options"] == hit["core_options"] < hit["source_options"]:
                exclusions[part["role"]].add(hit["core_id"])
    excluded=set().union(*exclusions.values()) if exclusions else set()
    out=RESULT/"e3/holdout_provenance.json"
    save_json(out,dict(rule="exact NFC/whitespace-normalised stem and all original options, order optional; includes author locked test",
                       prior_audit_sha256=sha(old_file),partitions=audit.records,
                       by_role={k:sorted(v) for k,v in exclusions.items()},exclude_for_sensitivity=sorted(excluded)))
    return out,excluded


def prepare():
    source=json.loads((PREVIOUS/"manifest.json").read_bytes())
    core_file,ext_file=PREVIOUS/"core.jsonl",PREVIOUS/"extended.jsonl"
    for name,file in [("core",core_file),("extended",ext_file)]:
        if sha(file)!=source["sets"][name]["sha256"]:
            raise ValueError(f"Frozen {name} bytes changed")
    core=rows(core_file)
    core_ids={r["base_id"] for r in core}
    core_stems={stem(r) for r in core}
    kept=[]
    items=[]
    for raw in ext_file.read_bytes().splitlines():
        r=json.loads(raw)
        if r["group"]=="native_math" and r["variant"]=="original" and r["base_id"] not in core_ids:
            kept.append(raw)
            items.append(r)
    if (Counter(r["benchmark"] for r in items)!=EXPECTED or len(items)!=1815
            or len({r["base_id"] for r in items})!=1815 or len({stem(r) for r in items})!=1815
            or any(stem(r) in core_stems for r in items)):
        raise ValueError("Panel uniqueness, discovery separation or strata changed")
    body=b"\n".join(kept)+b"\n"
    DATA.mkdir(parents=True,exist_ok=True)
    if PANEL.is_file() and PANEL.read_bytes()!=body:
        raise ValueError("Existing holdout differs")
    PANEL.write_bytes(body)
    overlap_path,excluded=provenance(items)
    save_json(MANIFEST,dict(core_sha256=sha(core_file),extended_sha256=sha(ext_file),sha256=sha(PANEL),
              n=len(items),by_benchmark=EXPECTED,unique_by_id=1815,unique_by_normalized_stem=1815,
              development_sensitivity_sha256=sha(overlap_path),sensitivity_exclusions=len(excluded),
              primary_contrasts=COMPARISONS[:2],macro="equal weight per benchmark",decision_margin_pp=3,
              seed=SEED,bootstrap_draws=10000))
    print(f"Frozen {len(items)} native items, {len(excluded)} author archive matches",flush=True)


def freeze_filters():
    """Bind sensitivity populations to the outcome-blind, item-level audits."""
    out=RESULT/"e3"
    audit=out/"audit_supplement.json"
    provenance_file=out/"holdout_provenance.json"
    source=json.loads(audit.read_bytes())
    ids={r["item_id"] for r in rows(PANEL)}
    author=set(source["author_suite_overlap_ids"])
    history=set(source["historical_overlap_ids"])
    bad=set(source["verified_bad_key_ids"])
    flagged=set(source["review_flag_ids"])
    if (sha(PANEL)!=source["holdout_sha256"] or
        author!=set(json.loads(provenance_file.read_bytes())["exclude_for_sensitivity"]) or
        not bad<=flagged or not (author|history|flagged)<=ids):
        raise ValueError("Supplement item identifiers disagree with the fixed panel or author audit")
    filters={"all":set(),"exclude_known_author_overlap":author,
             "exclude_project_history":history,"exclude_verified_key_issues":bad,
             "strict":author|history|bad,"strict_all_flags":author|history|flagged}
    counts={name:len(ids-values) for name,values in filters.items()}
    if list(counts.values()) != [1815,1781,1630,1809,1590,1585]:
        raise ValueError(f"Unexpected sensitivity populations {counts}")
    record=dict(panel_sha256=sha(PANEL),audit_sha256=sha(audit),provenance_sha256=sha(provenance_file),
                retained=counts,excluded_ids={name:sorted(values) for name,values in filters.items()})
    target=out/"confirm_filters.json"
    if target.exists():
        if json.loads(target.read_bytes())!=record:
            raise ValueError("Registered sensitivity populations changed")
    else:
        save_json(target,record)
    return filters


def evaluate():
    manifest=json.loads(MANIFEST.read_bytes())
    if sha(PANEL)!=manifest["sha256"]:
        raise ValueError("Held-out panel changed")
    out=RESULT/"e3"
    audit=out/"holdout_provenance.json"
    if sha(audit)!=manifest["development_sensitivity_sha256"]:
        raise ValueError("Sensitivity exclusion file changed")
    if not (out/"confirm_filters.json").exists():
        raise ValueError("Register the supplemental populations before scoring")
    filters=freeze_filters()
    models=list(MODELS)
    outputs={model:verified_run(out/folder,PANEL,model,RELEASES[model][1]) for model,folder in MODELS.items()}
    source=sorted(rows(PANEL),key=lambda r:r["item_id"])
    ranks,pairs,by_benchmark,paired_items=[],[],[],[]
    for r in source:
        q=r["item_id"]
        paired_items.append(dict(item_id=q,benchmark=r["benchmark"],gold=r["gold"],
                                 author_overlap=q in filters["exclude_known_author_overlap"],
                                 project_history=q in filters["exclude_project_history"],
                                 verified_key_issue=q in filters["exclude_verified_key_issues"],
                                 strict_excluded=q in filters["strict"],broad_excluded=q in filters["strict_all_flags"],
                                 **{m:outputs[m][q]["pred"] for m in models}))
    for tag,excluded in filters.items():
        items=[r for r in paired_items if r["item_id"] not in excluded]
        strata=[r["benchmark"] for r in items]
        matrix=np.array([[int(r[m]==r["gold"]) for m in models] for r in items])
        avg,boot=stratified_samples(matrix,strata)
        for column,m in enumerate(models):
            lo,hi=np.quantile(boot[:,column],[.025,.975])
            ranks.append(dict(panel=tag,model=m,n=len(matrix),correct=int(matrix[:,column].sum()),micro=matrix[:,column].mean(),
                              macro=avg[column],ci95_low=lo,ci95_high=hi))
            for d in sorted(set(strata)):
                idx=np.array(strata)==d
                sub=matrix[idx,column]
                by_benchmark.append(dict(panel=tag,model=m,benchmark=d,n=len(sub),correct=int(sub.sum()),accuracy=sub.mean()))
        for first,second in COMPARISONS:
            i,j=models.index(first),models.index(second)
            sample=boot[:,i]-boot[:,j]
            lo,hi=np.quantile(sample,[.025,.975])
            family_lo,family_hi=np.quantile(sample,[.0125,.9875])
            delta=matrix[:,i]-matrix[:,j]
            primary=(first,second) in COMPARISONS[:2]
            pairs.append(dict(panel=tag,first=first,second=second,n=len(items),primary=primary,
                              macro_delta=avg[i]-avg[j],gain=int(sum(delta>0)),loss=int(sum(delta<0)),
                              ci95_low=lo,ci95_high=hi,family97_5_low=family_lo if primary else None,
                              family97_5_high=family_hi if primary else None,
                              within_3pp=bool(family_lo>-.03 and family_hi<.03) if primary else None))
    for name,records in [("rankings",ranks),("paired",pairs),("domains",by_benchmark),("paired_items",paired_items)]:
        write_csv(out/(name+".csv"),records)
    print(ranks[:4],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","freeze-sensitivity","evaluate"])
    args=parser.parse_args()
    {"prepare":prepare,"freeze-sensitivity":freeze_filters,"evaluate":evaluate}[args.action]()
