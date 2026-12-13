"""Generate official TRIAGE suspicion/impact shortlists with a server-local Qwen3 reader."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/external_pruning_20261211/triage"
REVISION = "84019e5336f13edcbdc6e2a86884b7c95a0c1511"
SERVED = "triage-qwen3-8b"
PASSES = 5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def write(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    staged = path.with_suffix(".pending")
    staged.write_bytes(data.encode())
    staged.replace(path)


def prepare():
    questions = ROOT / "results/kev_scale_stability_20261203/questions.jsonl"
    rows = []
    for q in read(questions):
        if q["dataset"] != "Who&When":
            continue
        _, source, number = q["qid"].split("-")
        subset = {"handcrafted":"Hand-Crafted", "algorithm_generated":"Algorithm-Generated"}[source]
        path = ROOT / "vendor/who_when/Who&When" / subset / f"{int(number)}.json"
        raw = json.loads(path.read_text(encoding="utf8"))
        history = [{k:v for k,v in message.items() if k in {"content","name","role"}} for message in raw["history"]]
        rows.append(dict(qid=q["qid"], group=q["group"], subset=subset, question=raw["question"], history=history,
                         eligible=[c["id"] for c in q["candidates"]]))
    assert len(rows) == len({r["qid"] for r in rows}) == 134
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/"public_inputs.jsonl", sorted(rows, key=lambda r:r["qid"]))
    print(digest((OUT/"public_inputs.jsonl").read_bytes()))


def run(args):
    from triage.canonicalize.canonicalizer import Canonicalizer
    from triage.patching import llm_client
    from triage.risk import score_all
    from triage.stage2 import Stage2Runner, Stage2Config
    from triage.stage2b import Stage2bRunner
    from triage.cascade.config import CascadeConfig

    assert digest(args.inputs.read_bytes()) == args.sha256
    inputs = read(args.inputs)
    compiler = Canonicalizer()
    work = args.out
    work.mkdir(parents=True, exist_ok=True)
    context = threading.local()
    lock = threading.Lock()
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    transport = build_opener(ProxyHandler({}))

    class LocalReader:
        def __init__(self, config):
            self.config = config

        def complete(self, prompt):
            # Only replace the HTTP transport. Prompt, temperature, parsing and parse retries are TRIAGE's.
            body = dict(model=SERVED, messages=[dict(role="user",content=prompt)], temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens, seed=42, chat_template_kwargs={"enable_thinking":False})
            req = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
            with transport.open(req, timeout=600) as response:
                answer = json.loads(response.read())
            choice = answer["choices"][0]
            raw = choice["message"]["content"]
            rec = dict(qid=context.qid, pass_index=context.pass_index, prompt_sha256=digest(prompt.encode()),
                       response_sha256=digest(raw.encode()), response=raw, request_id=answer["id"],
                       usage=answer["usage"], finish_reason=choice["finish_reason"])
            with lock, (context.block/"responses.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(rec,ensure_ascii=False)+"\n")
            return llm_client.LLMResponse(content=raw, provider="vllm", model=SERVED, request_id=answer["id"],
                                          finish_reason=choice["finish_reason"], raw_response=answer)

    class LoggedGenerator(score_all.ScoreAllCandidateGenerator):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.pass_index = len(generators)+1
            generators.append(self)

        def score_trace(self, trace, valid_ids):
            context.qid, context.pass_index, context.block = trace.trace_id, self.pass_index, block
            return super().score_trace(trace, valid_ids)

    llm_client.create_llm_client = LocalReader
    score_all.ScoreAllCandidateGenerator = LoggedGenerator
    start_chunk, num_chunks = args.start_chunk, (len(inputs)+args.chunk_size-1)//args.chunk_size
    for n in range(start_chunk, num_chunks, args.stride):
        name = f"chunk{n:02d}"
        block = work/name
        if (block/"done.json").exists():
            prior = json.loads((block/"done.json").read_text())
            assert prior["input_sha256"] == args.sha256 and prior["size"] == args.chunk_size
            continue
        subset = inputs[n*args.chunk_size:(n+1)*args.chunk_size]
        stage0 = block/"0_canonicalize"
        stage0.mkdir(parents=True, exist_ok=True)
        traces = [compiler.canonicalize_trace(r["qid"],r["question"],r["history"],r["subset"]) for r in subset]
        issues = []
        for r,t in zip(subset,traces,strict=True):
            assert t.groundtruth_answer is None and len(t.steps)==len(r["history"])
            assert all(s.step_id==i and s.content==r["history"][i].get("content","") for i,s in enumerate(t.steps))
            issues.append(dict(qid=r["qid"], **compiler.validate_trace(t)))
        write(stage0/"traces.jsonl",[t.model_dump(mode="json") for t in traces])
        write(stage0/"labels.jsonl",[])
        write(stage0/"trace_validation.jsonl",issues)
        # A failed chunk can be rerun; preserve its previous generated responses as a separate attempt.
        responses = block/"responses.jsonl"
        if responses.exists():
            attempt = 1+len(list(block.glob("responses.attempt-*.jsonl")))
            responses.rename(block/f"responses.attempt-{attempt}.jsonl")
        generators = []
        config = Stage2Config(run_id=name, input_dir=str(work), output_dir=str(work), llm_provider="vllm",
                              llm_model=SERVED, max_concurrent=args.workers, score_all_passes=PASSES)
        runner = Stage2Runner(config)
        runner.run()
        stats = runner.stats["score_all_stats"]
        # Keep native priors/allowlist even when a genuine generated reply fails the official parser.
        Stage2bRunner(name,block,CascadeConfig(top_m=3)).run()
        assert len(generators)==PASSES
        write(block/"done.json",[dict(input_sha256=args.sha256, size=args.chunk_size, traces=len(subset),
                                      qids=[r["qid"] for r in subset], runner_sha256=digest(Path(__file__).read_bytes()),
                                      official_sha=REVISION, rows_sha256=digest(responses.read_bytes()))])
        print("Finished",name,len(subset),"traces",stats["total_calls"],"calls", flush=True)


def summarize(args):
    from triage.risk.score_all import _extract_scores, _parse_score_dict

    public = {r["qid"]:r for r in read(args.inputs)}
    menus, differences, dataset_issues, trace_quality = [], [], [], []
    calls, tokens, reasons, parsed, unique_ids = [], [], Counter(), Counter(), set()
    coverage = Counter()
    prompt_example = {0:0.05,3:0.85,7:0.40,1:0.10}
    for block in sorted(args.out.glob("chunk*")):
        m = read(block/"done.json")[0]
        assert m["input_sha256"] == digest(args.inputs.read_bytes())
        assert m["rows_sha256"] == digest((block/"responses.jsonl").read_bytes())
        responses = read(block/"responses.jsonl")
        for r in responses:
            assert r["request_id"] not in unique_ids
            unique_ids.add(r["request_id"])
            tokens.append(r["usage"]["prompt_tokens"])
            reasons[r["finish_reason"]]+=1
        calls.extend(responses)
        s2 = block/"2_candidates"
        stats = json.loads((s2/"stage2_summary.json").read_text())["score_all_stats"]
        for k in ("parse_failures","total_calls","cache_hits","parse_successes","content_filter_skips","runtime_error_skips"):
            parsed[k]+=stats[k]
        filtered = {r["trace_id"]:[c["step_id"] for c in r["candidates"]] for r in read(s2/"candidates.jsonl")}
        by_pass = defaultdict(list)
        for r in responses:
            by_pass[r["qid"],r["pass_index"]].append(r)
        per_trace = defaultdict(list)
        for (qid, pass_index), attempts in sorted(by_pass.items()):
            reply = attempts[-1]
            response = reply["response"]
            valid_ids = set(filtered[qid])
            scored = _extract_scores(response,valid_ids) or {}
            coverage["requested_patchable_scores"] += len(valid_ids)
            coverage["explicit_patchable_scores"] += len(scored)
            coverage["passes_with_any_missing_patchable_scores"] += len(scored) < len(valid_ids)
            coverage["passes_with_no_patchable_scores"] += not scored
            # Check the four printed example IDs, including any out-of-range IDs, before candidate filtering.
            observed = _extract_scores(response,set(range(max(10,len(public[qid]["history"])+10)))) or {}
            coverage["passes_matching_example_id_set"] += set(observed) == set(prompt_example)
            coverage["passes_matching_exact_example_ids_and_values"] += observed == prompt_example
            intact = False
            for fragment in re.findall(r"\{[^{}]+\}", response):
                try:
                    parsed_fragment = _parse_score_dict(json.loads(fragment),valid_ids)
                    intact |= bool(parsed_fragment) and parsed_fragment == scored
                except (ValueError, TypeError):
                    continue
            per_trace[qid].append(dict(pass_index=pass_index, attempts=len(attempts),
                                       valid_score_count=len(scored), expected_score_count=len(valid_ids),
                                       absent_step_ids=sorted(valid_ids-set(scored)),
                                       exact_example=observed==prompt_example, example_keys=set(observed)==set(prompt_example),
                                       parser_empty_fallback=not scored,
                                       parser_salvaged_nonintact_json=bool(scored) and not intact,
                                       explicit_zero_step_ids=sorted(i for i,v in scored.items() if v==0),
                                       raw_sha256=reply["response_sha256"],
                                       parsed_sha256=digest(json.dumps(scored,sort_keys=True).encode())))
        for qid, scores in sorted(per_trace.items()):
            expected=sum(s["expected_score_count"] for s in scores)
            actual=sum(s["valid_score_count"] for s in scores)
            unique_raw=len({s["raw_sha256"] for s in scores})
            unique_parsed=len({s["parsed_sha256"] for s in scores})
            trace_quality.append(dict(qid=qid, group=public[qid]["group"], passes=len(scores),
                                      explicit_patchable_scores=actual, expected_patchable_scores=expected,
                                      score_coverage=actual/expected if expected else None,
                                      copied_example_passes=sum(s["exact_example"] for s in scores),
                                      parser_empty_fallback_passes=sum(s["parser_empty_fallback"] for s in scores),
                                      missing_score_passes=sum(bool(s["absent_step_ids"]) for s in scores),
                                      parser_salvage_passes=sum(s["parser_salvaged_nonintact_json"] for s in scores),
                                      retry_calls=sum(s["attempts"]-1 for s in scores),
                                      distinct_raw_passes=unique_raw, distinct_parsed_passes=unique_parsed,
                                      any_repeated_raw=unique_raw<len(scores), all_raw_identical=unique_raw==1,
                                      pass_details=scores))
        for r in read(s2/"score_all_passes.jsonl"):
            values=[x["steps"] for x in r["passes"]]
            assert len(values)==PASSES
            differences.append(len({json.dumps(v,sort_keys=True) for v in values}))
        dataset_issues.extend(r for r in read(block/"0_canonicalize/trace_validation.jsonl") if not r["valid"])
        cascade = {r["trace_id"]:r for r in read(block/"2b_cascade/cascade_decisions.jsonl")}
        for r in read(block/"2b_cascade/replay_allowlist.jsonl"):
            qid=r["trace_id"]
            p=public[qid]
            native=r["allowed_step_ids"]
            decision=cascade[qid]
            assert set(native)==set(decision["topM_step_ids"])
            assert all(0<=i<len(p["history"]) for i in native) and set(native)<=set(filtered[qid])
            sids=[f"s{i+1:04d}" for i in native]
            order=[i for i in p["eligible"] if i in sids]
            menus.append(dict(dataset="Who&When",qid=qid,group=p["group"],arm="triage",order=order,
                              native_step_ids=native,native_candidate_ids=r["allowed_candidate_ids"],
                              cascade_prefilter_k=decision["K"],cascade_prefilter_step_ids=decision["topK_step_ids"],
                              project_ineligible=[i for i in sids if i not in order],patchable_steps=filtered[qid]))
    assert len(menus) == len({x["qid"] for x in menus}) == len(public)==134
    assert parsed["total_calls"]==len(calls)
    write(args.out.parent/"menus.jsonl",sorted(menus,key=lambda x:x["qid"]))
    assert len(trace_quality)==len(public) and all(r["passes"]==PASSES for r in trace_quality)
    write(args.out.parent/"trace_quality.jsonl",sorted(trace_quality,key=lambda x:x["qid"]))
    by_trace=defaultdict(set)
    for r in calls:
        by_trace[r["qid"]].add(r["response_sha256"])
    summary=dict(traces=len(menus),actual_k=dict(Counter(len(x["order"]) for x in menus)),
                 cascade_prefilter_k_histogram=Counter(x["cascade_prefilter_k"] for x in menus),
                 empty=[x["qid"] for x in menus if not x["order"]],canonical_validation_issues=dataset_issues,
                 excluded_noneligible=sum(len(x["project_ineligible"]) for x in menus),
                 call_statistics=parsed, raw_finish_reasons=reasons, prompt_tokens_range=[min(tokens),max(tokens)],
                 generation_tokens_range=[min(r["usage"]["completion_tokens"] for r in calls),
                                          max(r["usage"]["completion_tokens"] for r in calls)],
                 final_response_score_coverage=coverage,
                 copied_example_passes_per_trace=Counter(x["copied_example_passes"] for x in trace_quality),
                 missing_score_passes_per_trace=Counter(x["missing_score_passes"] for x in trace_quality),
                 traces_with_any_repeat=sum(x["any_repeated_raw"] for x in trace_quality),
                 distinct_parsed_passes=Counter(differences), distinct_raw_responses=Counter(len(v) for v in by_trace.values()),
                 no_request_id_repeated=True, run_id="Qwen3-8B, BF16, 5 real greedy passes, seed 42, thinking disabled",
                 source_revision=REVISION, source_data_sha256=digest(args.inputs.read_bytes()),
                 menus_sha256=digest((args.out.parent/"menus.jsonl").read_bytes()))
    (args.out.parent/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","summarize"))
    p.add_argument("--inputs",type=Path,default=OUT/"public_inputs.jsonl")
    p.add_argument("--out",type=Path,default=OUT/"native")
    p.add_argument("--sha256")
    p.add_argument("--port",type=int,default=18743)
    p.add_argument("--chunk-size",type=int,default=24)
    p.add_argument("--start-chunk",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--workers",type=int,default=16)
    a=p.parse_args()
    if a.action=="prepare":
        prepare()
    elif a.action=="run":
        run(a)
    else:
        summarize(a)
