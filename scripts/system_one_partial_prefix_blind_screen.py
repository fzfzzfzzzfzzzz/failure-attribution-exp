"""Screen the two budgets of the option-blind trajectories with the archive processor."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from system_one_partial_prefix_blind import BASE, ROOT, RUN, SEED, as_lines, frozen, load, sha


def main():
    import system_one_partial_prefix_data as common
    from transformers import AutoTokenizer
    clean_src = Path(common.__file__)
    base = ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/BASE
    tok = AutoTokenizer.from_pretrained(base,local_files_only=True)
    p=RUN/"panel.jsonl";rp=RUN/"teacher_raw.jsonl"
    protocol=json.loads((RUN/"protocol.json").read_bytes())
    assert sha(p)==protocol["panel_sha256"] and sha(base/"tokenizer.json")==protocol["base_hashes"]["tokenizer.json"]
    assert sha(rp)==json.loads((RUN/"generation_summary.json").read_bytes())["joined_sha256"]
    panel=load(p); traces=load(rp)
    texts={}
    for row in traces:
        k=row["dataset"],row["qid"]
        assert k not in texts
        assert row["completion"]==tok.decode(row["completion_ids"],skip_special_tokens=True)
        texts[k]=row["completion"]
    assert set(texts)=={(q["dataset"],q["qid"]) for q in panel} and len(panel)==48
    paired,audit=common.make_interventions(panel,texts,tok,salt=SEED,budgets=(32,96))
    assert len(paired)==96 and len(audit)==48
    seen=set()
    for q in paired:
        k=q["dataset"],q["qid"],q["budget"]
        assert k not in seen and q["qid"]!=q["donor_qid"] and (q["dataset"],q["donor_qid"]) in texts
        assert len(q["own_ids"])==len(q["donor_ids"])==q["realized_tokens"]<=q["budget"]
        seen.add(k)
    frozen(RUN/"interventions.jsonl",as_lines(paired))
    frozen(RUN/"cleaning_audit.jsonl",as_lines(audit))
    counts={}
    for budget in (32,96):
        grp=[q["realized_tokens"] for q in paired if q["budget"]==budget]
        counts[str(budget)]=dict(n=len(grp),zero=sum(n==0 for n in grp),full=sum(n==budget for n in grp),
                                 median=median(grp),mean=sum(grp)/len(grp))
    meta=dict(salt=SEED,source_sha256=sha(Path(__file__)),common_module_sha256=sha(clean_src),
        use="Same completion string and tokenizer type as archive, decoded with skip_special_tokens before shared screening.",
        original_trajectory_sha256=sha(rp),interventions_sha256=sha(RUN/"interventions.jsonl"),
        audit_sha256=sha(RUN/"cleaning_audit.jsonl"),panel_sha256=sha(p),counts=counts)
    frozen(RUN/"screening_summary.json",(json.dumps(meta,ensure_ascii=False,indent=2)+"\n").encode())
    print(meta,flush=True)


if __name__=="__main__":
    main()
