"""CPU-only independent re-serialization, input, rank, paired-transition and cost replay for strict results."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import statistics

from tokenizers import AddedToken, Tokenizer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/system_one_partial_prefix_20261203"
BASE = "1001bb4d826a52d1f399e183466143f4da7b741b"
TOKENIZER_SHA = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
ARMS = ("none","own","donor","filler")
PREAMBLE = ("Identify the quantities or concepts in the question and explain the relationships needed to reason "
            "about it. Give only intermediate analysis. Stop before a conclusion or a final answer."
            "\n\nQuestion: ")
SUFFIX = "\n\nIntermediate analysis:"


def load(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def ids_hash(ids):
    return sha256(("["+",".join(map(str,ids))+"]").encode("ascii")).hexdigest()


def freeze(path,data):
    if path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)


def indexed(rows):
    ans={(r["dataset"],r["qid"]):r for r in rows}
    assert len(ans)==len(rows)
    return ans


def native_stream(q,tok):
    def token(s):return tok.token_to_id(s)
    def text(s):return tok.encode(re.sub(r"<\|([A-Za-z0-9_]+)\|>",r"<¦\1¦>",s),add_special_tokens=False).ids
    span=[token("<|fim_prefix|>"),*text(q["evidence"]),token("<|fim_middle|>"),*text(q["instruction"])]
    ends=[]
    for c in q["candidates"]:
        opt=c["id"] if not c["text"] else c["id"]+": "+c["text"]
        span.extend([token("<|box_start|>"),*text(opt),token("<|box_end|>")])
        ends.append(len(span)-1)
    return span+[token("<|fim_suffix|>")],ends


def blind_prompts(tok):
    p=OUT/"blind"
    source=indexed(load(ROOT/"results/system_one_d123_20261202/real_train.jsonl"))
    panel=indexed(load(p/"strict/panel.jsonl")); rows=indexed(load(p/"teacher_raw.jsonl"))
    inputs=indexed(load(p/"teacher_inputs.jsonl"))
    assert panel.keys()==rows.keys()==inputs.keys() and len(rows)==48
    expected=set()
    for ds in ("AQuA-RAT","CommonsenseQA"):
        candidates=[q for d,q in source if d==ds]
        ordered=sorted(candidates,key=lambda k:sha256(f"partial-prefix-dev-v1|{ds}|{k}".encode()).digest())
        expected.update((ds,k) for k in ordered[:24])
    assert set(panel)==expected
    for key,r in rows.items():
        old=source[key];i=inputs[key];q=panel[key]
        assert set(i)=={"dataset","qid","split","evidence"} and i["evidence"]==old["evidence"]==q["evidence"]
        assert old["candidates"]==q["candidates"] and old["split"]=="real_train" and i["split"]=="dev"
        s=PREAMBLE+old["evidence"]+SUFFIX
        assert s==r["prompt"] and r["prompt_sha256"]==sha256(s.encode()).hexdigest()
        assert tok.encode(s,add_special_tokens=False).ids==r["prompt_ids"] and len(r["prompt_ids"])==r["input_tokens"]
        assert tok.decode(r["completion_ids"],skip_special_tokens=False)==r["raw_text"]
        assert len(r["completion_ids"])==r["output_tokens"]<=128
    return dict(n=len(rows),sample_recomputed_from_real_train=True,prompt_text_and_token_ids_identical=48,
            source_fields=list(sorted(next(iter(inputs.values())).keys())),
            verification="Reconstructed the full prompt from the original stem alone plus literal fixed instruction "
                         "and suffix; no candidate or label was appended. Algebraic symbols present in a stem remain.",
            source_sha256=sha(ROOT/"results/system_one_d123_20261202/real_train.jsonl"),teacher_raw_sha256=sha(p/"teacher_raw.jsonl"))


def audit():
    # Only the strict main scores trigger this independent label join.
    decision=OUT/"analysis/decision.json"
    required=[decision,*[OUT/f"run_{p}_strict"/f for p in ("archived","blind") for f in ("predictions.jsonl","complete.json")]]
    assert all(p.exists() for p in required),"Wait for both complete strict exports and the main decision"
    official=json.loads(decision.read_bytes())
    conf=ROOT/"configs/system_one_partial_prefix_20261203.json"
    assert official["protocol_sha256"]==sha(conf)
    path=ROOT/f".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots/{BASE}/tokenizer.json"
    assert sha(path)==TOKENIZER_SHA
    tok=Tokenizer.from_file(str(path))
    decoder=path.with_name("tokenizer_config.json")
    assert sha(decoder)=="3891e840d7dc5fca0af33d3a25083a735e36fe06214e3f707024820cb6b9f89c"
    for number,spec in sorted(json.loads(decoder.read_bytes())["added_tokens_decoder"].items(),key=lambda x:int(x[0])):
        tok_id=tok.token_to_id(spec["content"])
        if tok_id is None:
            token=AddedToken(**spec)
            (tok.add_special_tokens if spec["special"] else tok.add_tokens)([token])
        assert tok.token_to_id(spec["content"])==int(number)
    prompt_audit=blind_prompts(tok)
    main_rows={(r["panel"],r["dataset"],r["qid"],r["budget"]):r for r in load(OUT/"analysis/scored.jsonl")}
    table=[];checks={};per_q=[];primary=[]
    schema_checks=Counter()
    for panel in ("archived","blind"):
        pub=OUT/panel/"strict"; data=OUT/f"run_{panel}_strict"
        questions=indexed(load(pub/"panel.jsonl"))
        prefixes={(r["dataset"],r["qid"],r["budget"]):r for r in load(pub/"interventions.jsonl")}
        log=load(data/"predictions.jsonl")
        complete=json.loads((data/"complete.json").read_bytes())
        cfg=json.loads((data/"settings.json").read_bytes())
        assert complete["reader_sha"]==sha(data/"predictions.jsonl")
        assert complete["rows"]==len(log)==8*len(questions)
        assert cfg["inputs"]==complete["input_hashes"]=={"panel":sha(pub/"panel.jsonl"),"interventions":sha(pub/"interventions.jsonl")}
        against=ROOT/"results"/("system_one_d123_20261202/labels/real_train.jsonl" if panel=="blind" else "system_one_recovery_20261202/panel_labels.jsonl")
        gold={k:r["gold"] for k,r in indexed(load(against)).items() if k in questions}
        assert gold.keys()==questions.keys()
        records={(r["dataset"],r["qid"],r["budget"],r["condition"]):r for r in log}
        assert len(records)==len(log)
        period=tok.encode(".",add_special_tokens=False).ids
        assert period==[cfg["period_id"]]
        costs=defaultdict(list);outcomes={}
        for (ds,uid),q in questions.items():
            key=(ds,uid); order=[c["id"] for c in q["candidates"]]
            assert set(gold[key])<=set(order) and gold[key]
            orig,ends=native_stream(q,tok)
            hsh=ids_hash(orig)
            candidate_hash=set();candidate_hidden=set()
            stems=[]; logits_by_ids={}
            for budget in (32,96):
                ptr=prefixes[ds,uid,budget]
                mains=main_rows[panel,ds,uid,budget]
                assert mains["gold"]==gold[key]
                n=ptr["realized_tokens"]
                assert n==len(ptr["own_ids"])==len(ptr["donor_ids"])<=budget
                assert ptr["donor_qid"]!=uid and (ds,ptr["donor_qid"]) in questions
                now={}
                for arm,extra in (("none",[]),("own",ptr["own_ids"]),("donor",ptr["donor_ids"]),("filler",period*n)):
                    r=records[ds,uid,budget,arm]; assert r["order"]==order
                    assert r["donor_qid"]==ptr["donor_qid"] and r["matched_tokens"]==n
                    assert r["realized_tokens"]==len(extra) and r["base_input_tokens"]==len(orig)
                    assert r["extra_ids_sha256"]==ids_hash(extra)
                    amended=orig[:-1]+extra+orig[-1:]
                    assert r["native_ids_sha256"]==hsh and r["physical_ids_sha256"]==ids_hash(amended)
                    assert r["candidate_positions"]==ends and r["original_decision_position"]==len(orig)-1
                    assert r["decision_position"]==len(amended)-1 and r["input_tokens"]==len(amended)
                    assert r["forwards"]==2 and r["forward_shapes"]==[[1,len(orig)-1],[1,len(extra)+1]]
                    for field in ("candidate_keys_sha256","candidate_hidden_sha256"):
                        assert re.fullmatch(r"[0-9a-f]{64}",r[field])
                    candidate_hash.add(r["candidate_keys_sha256"]);candidate_hidden.add(r["candidate_hidden_sha256"])
                    z=r["logits"];p=r["probabilities"]
                    assert list(z)==order==list(p) and all(math.isfinite(v) for v in z.values())
                    ranked=sorted(order,key=lambda k:-z[k])
                    weights=[math.exp(z[c]-z[ranked[0]]) for c in order];normalizer=sum(weights)
                    independent=dict(zip(order,[a/normalizer for a in weights],strict=True))
                    assert max(abs(p[c]-independent[c]) for c in order)<4e-7
                    assert r["prediction"]==ranked[0] and p[ranked[0]]==max(p.values())
                    assert logits_by_ids.setdefault(tuple(extra),r["logits"])==r["logits"]
                    rank=min(ranked.index(k)+1 for k in gold[key])
                    m=mains["arms"][arm];correct=rank==1
                    assert m["prediction"]==ranked[0] and bool(m["correct"])==correct
                    gold_logp=math.log(sum(independent[c] for c in gold[key]))
                    assert abs(m["logp_gold"]-gold_logp)<1e-9
                    assert 0<r["seconds"] and math.isfinite(r["seconds"]) and r["seconds"]==m["seconds"]
                    now[arm]=dict(pred=ranked[0],gold_rank=rank,correct=correct,ranking=ranked,
                                  gold_log_probability=gold_logp,seconds=r["seconds"])
                    schema_checks["hash_rank_logit_gold_prob_records"]+=1
                    if arm in ("own","donor"):
                        schema_checks["own_donor_insertions"]+=1
                for arm in ARMS:
                    ds_sets=["all",ds]
                    if ds!="RegisterMod10":ds_sets.append("real")
                    for scope in ds_sets:
                        costs[budget,scope,arm].append((now[arm]["seconds"],now["none"]["seconds"]))
                if budget==96:
                    per_q.append(dict(panel=panel,dataset=ds,qid=uid,gold=gold[key],order=order,
                        keys_sha256=next(iter(candidate_hash)),hidden_sha256=next(iter(candidate_hidden)),
                        ranks={arm:v["ranking"] for arm,v in now.items()},
                        gold_ranks={arm:v["gold_rank"] for arm,v in now.items()}))
                    outcomes[key]=now
                stems.append(now["none"]["pred"])
            assert len(candidate_hash)==len(candidate_hidden)==1 and len(set(stems))==1
            for name in ("own_ids","donor_ids"):
                s,l=prefixes[ds,uid,32],prefixes[ds,uid,96]
                assert s[name]==l[name][:len(s[name])] and s["donor_qid"]==l["donor_qid"]
        for (budget,scope,arm),values in sorted(costs.items()):
            a=[x for x,_ in values];b=[y for _,y in values];ratio=[x/y for x,y in values]
            table.append(dict(panel=panel,budget=budget,scope=scope,condition=arm,n_comparable_questions=len(a),
                median_reader_ms=statistics.median(a)*1000,mean_reader_ms=statistics.mean(a)*1000,
                ratio_median_to_none=statistics.median(a)/statistics.median(b),
                ratio_mean_to_none=statistics.mean(a)/statistics.mean(b),
                paired_median_ratio=statistics.median(ratio),paired_mean_ratio=statistics.mean(ratio)))
        real=[r for k,r in outcomes.items() if k[0]!="RegisterMod10"]
        assert len(real)==(48 if panel=="blind" else 20)
        counts={arm:sum(q[arm]["correct"] for q in real) for arm in ARMS}
        comparisons={}
        for arm in ("none","donor","filler"):
            fixed=sum(not q[arm]["correct"] and q["own"]["correct"] for q in real)
            harmed=sum(q[arm]["correct"] and not q["own"]["correct"] for q in real)
            diff=counts["own"]-counts[arm]
            assert diff==fixed-harmed
            comparisons[arm]=dict(fixed=fixed,harmed=harmed,net=diff,n=len(real),gain=diff/len(real))
            if arm in ("none","donor"):
                primary.append(diff*20>=len(real) if panel=="blind" else diff>0)
                m,=[r for r in official["primary"] if r["panel"]==panel and r["comparator"]==arm]
                assert (m["repaired"],m["harmed"],m["correct_own"],m["correct_comparator"],m["n"])==(fixed,harmed,counts["own"],counts[arm],len(real))
                assert abs(m["accuracy_delta"]-diff/len(real))<1e-13
        checks[panel]=dict(n_all=len(questions),n_primary_real=len(real),correct_96=counts,paired_96=comparisons,
                  reader_predictions_sha256=sha(data/"predictions.jsonl"),prefixes_sha256=sha(pub/"interventions.jsonl"),
                  gold_source_sha256=sha(against),candidate_hidden_and_key_digests_identical_within_every_question=True)
    assert len(primary)==4 and all(primary)==official["pass_to_self_generation"]
    result=dict(blind_generation=prompt_audit,panels=checks,check_counts=schema_checks,
           pass_to_self_generation=all(primary),primary_qid_level_rankings=per_q,
           notes="Candidate hidden/key hashes are checked for invariance across all eight calls for each question; "
           "source tensors were not rerun. Extra token and full native/modified physical sequences were independently "
           "rebuilt on CPU for every row. Reader costs exclude external teacher generation.",
           source_sha256=sha(Path(__file__)),decision_sha256=sha(decision))
    dest=OUT/"independent";dest.mkdir(parents=True,exist_ok=True)
    f=io.StringIO(newline="");writer=csv.DictWriter(f,list(table[0]),lineterminator="\n");writer.writeheader();writer.writerows(table)
    freeze(dest/"reader_cost.csv",f.getvalue().encode())
    result["reader_cost_sha256"]=sha(dest/"reader_cost.csv")
    freeze(dest/"audit.json",(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(dict(panels=checks,passed=all(primary),n=schema_checks),ensure_ascii=False))


if __name__=="__main__":
    audit()
