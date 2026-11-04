"""Inference-only process. This module never imports ingestion or scoring."""
import argparse
import json
from pathlib import Path
import time
import sys
import os
import yaml
from .io import digest, read_json, read_jsonl, write_json, sha256_file
from .models.kev import KevSystemOne
from .prompts.build import Encoder, build_request, chronological_blocks
from .security import install_audit_guard, landlock_read_allowlist, system_read_paths

ALLOWED_CONFIG={"method","model_revision","base_revision","kev_commit","seed","prompt_version","api_model",
    "base_url","timeout_seconds","max_input_tokens","candidate_snippet_tokens","query_cap_tokens",
    "initial_step_cap_tokens","tokenizer_json","max_candidates","retry_policy","dtype"}


def validate_config(config):
    unknown=set(config)-ALLOWED_CONFIG
    if unknown:
        raise ValueError(f"unsupported inference config fields (private paths are forbidden): {sorted(unknown)}")
    assert config["method"]=="kev_choice_zs"
    if config.get("retry_policy",0)!=0: raise ValueError("P1 uses zero client retries")
    if config.get("max_candidates",255)>255: raise ValueError("choice supports at most 255 options")


def recover_tail(path,resume):
    """Recover only an interrupted final append, never discard a complete row."""
    path=Path(path)
    if not path.exists():return
    data=path.read_bytes()
    if not data or data.endswith(b"\n"):return
    if not resume:raise RuntimeError("unterminated result row; use --resume")
    end=data.rfind(b"\n")+1
    tail=data[end:]
    try:
        json.loads(tail)
    except (ValueError,UnicodeDecodeError):
        with path.open("r+b") as f:f.truncate(end)
    else:
        with path.open("ab") as f:f.write(b"\n")


def run(root, config_path, split, limit=None, resume=False, order_seed=None, dry_run=False):
    root=Path(root).resolve()
    config_path=Path(config_path).resolve()
    install_audit_guard(root)
    config=yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    tokenizer=(root/config["tokenizer_json"]).resolve()
    if not tokenizer.is_relative_to(root/".cache"):
        raise ValueError("tokenizer must be a pinned public cache file")
    out=root/"results"/(f"p1_{split}_{config['prompt_version']}"+(f"_n{limit}" if limit is not None else "")+(f"_order{order_seed}" if order_seed is not None else "")+("_dryrun" if dry_run else ""))
    out.mkdir(parents=True,exist_ok=True)
    isolation=landlock_read_allowlist(system_read_paths()+[root/"src",config_path,tokenizer,
        root/"data/processed/traces.jsonl",root/"data/splits",out], required=False)
    enc=Encoder(tokenizer)
    ids=read_json(root/f"data/splits/{split}.json")
    id_set=set(ids)
    traces={r["trace_id"]:r for r in read_jsonl(root/"data/processed/traces.jsonl") if r["trace_id"] in id_set}
    if limit is not None:
        if split=="dev":
            # Public-only round-robin coverage of frameworks, fixed hash order.
            strata={}
            for trace_id in ids:
                strata.setdefault(traces[trace_id]["subset"],[]).append(trace_id)
            for group in strata.values():group.sort(key=lambda i:digest([config["seed"],i]))
            ordered=[]
            while any(strata.values()):
                for group in (strata[k] for k in sorted(strata)):
                    if group:ordered.append(group.pop(0))
            ids=ordered[:limit]
        else:ids=ids[:limit]
    source_hash=digest({str(p.relative_to(root/"src")):sha256_file(p) for p in sorted((root/"src/fa_exp").rglob("*.py"))})
    if split=="ww_locked" and not dry_run:
        freeze=read_json(root/"data/splits/p1_prompt_freeze.json")
        if freeze["config_hash"]!=digest(config) or freeze["source_hash"]!=source_hash or freeze["dev_smoke_valid"]<20 or freeze["dev_comparison_n"]<100:
            raise RuntimeError("P1 test gate: successful 20-dev smoke, 100-dev comparison and matching frozen config required")
    identity=dict(config_hash=digest(config),split=split,trace_ids=ids,source_hash=source_hash,
                  trace_hash=digest([traces[i] for i in ids]), order_seed=order_seed,dry_run=dry_run)
    manifest_path=out/"run_manifest.json"
    if manifest_path.exists():
        old=read_json(manifest_path)
        if old["identity"]!=identity: raise RuntimeError("resume config/data/order mismatch; use another result directory")
        if not resume: raise RuntimeError("run exists; pass --resume")
    else:
        write_json(manifest_path,dict(identity=identity,config=config,read_isolation=isolation,
                                     code_revision=os.environ.get("FA_EXP_GIT_COMMIT"),source_hash=source_hash))
    predictions=out/("input_audit.jsonl" if dry_run else "predictions.jsonl")
    recover_tail(predictions,resume)
    existing=list(read_jsonl(predictions)) if predictions.exists() else []
    done={r["trace_id"] for r in existing}
    if len(done)!=len(existing): raise RuntimeError("duplicate trace IDs in prior results")
    predictor=None
    if not dry_run:
        predictor=KevSystemOne(config["base_url"],config["timeout_seconds"])
        # Infrastructure failure aborts the run without marking any traces run.
        meta=predictor.metadata()
        models=meta.get("models",[])
        if not models or models[0].get("base")!="Qwen/Qwen3.5-4B-Base" or models[0].get("dtype")!="bfloat16":
            raise RuntimeError("service model or dtype does not match the registered BF16 Kev-4B experiment")
        write_json(out/"service_metadata.json",meta)
        warmup={"model":config.get("api_model","kev-4b"),"state":"Task: copy a number. Planner says 2, Worker copies 3. The task failed.",
                "questions":{"warmup":{"type":"choice","instructions":"Which step caused the failure?","criteria":{"s0001":"Planner says 2","s0002":"Worker copies 3"}}}}
        warmed=predictor.predict(warmup)
        expected_kernel=digest(warmed.get("provenance",{}).get("kernel_environment"))
        write_json(out/"warmup.json",warmed)
    with predictions.open("a",encoding="utf-8",newline="\n") as target:
        for trace_id in ids:
            if trace_id in done: continue
            trace=traces[trace_id]
            row=dict(trace_id=trace_id,method=config["method"],model_revision=config["model_revision"],
                     prompt_version=config["prompt_version"],seed=config["seed"],pred_step_id=None,pred_agent_id=None,
                     valid_output=False,error=None,peak_vram_mb=None,candidate_count=0,input_tokens=0,
                     request_count=0,request_records=[],isolation=isolation)
            started=time.perf_counter()
            try:
                candidates=[s["step_id"] for s in trace["steps"] if s["candidate"] and s["agent_id"]]
                row["candidate_count"]=len(candidates)
                blocks=chronological_blocks(candidates,config.get("max_candidates",255))
                row["selection_strategy"]="direct" if len(blocks)==1 else "chronological_hierarchy"
                winners=[]
                def call(candidate_ids):
                    request,info=build_request(trace,enc,config,candidate_ids,order_seed)
                    row["request_count"]+=1
                    row["input_tokens"]+=info["input_tokens"]
                    record=dict(**info)
                    req_dir=out/"requests";req_dir.mkdir(exist_ok=True)
                    write_json(req_dir/f"{trace_id}-{row['request_count']}.json",request)
                    row["request_records"].append(record)
                    if dry_run: return candidate_ids[0]  # control flow only; never saved as a prediction
                    answer=predictor.predict(request)
                    record["response"]=answer
                    if answer.get("provenance",{}).get("model_revision")!=config["model_revision"]:
                        raise ValueError("server model provenance mismatch")
                    if digest(answer.get("provenance",{}).get("kernel_environment"))!=expected_kernel:
                        raise ValueError("server kernel environment changed during the run")
                    if answer["usage"]["input_tokens"]!=info["input_tokens"]:
                        raise ValueError("client/server tokenizer or token accounting mismatch")
                    peak=answer.get("measurement",{}).get("peak_vram_mb")
                    if peak is not None: row["peak_vram_mb"]=max(row["peak_vram_mb"] or 0,peak)
                    return answer["answers"]["decisive_step"]["choice"]
                while len(blocks)>1:
                    winners=[call(b) for b in blocks]
                    blocks=chronological_blocks(winners,config.get("max_candidates",255))
                pred=call(blocks[0])
                if not dry_run:
                    row["pred_step_id"]=pred
                    row["pred_agent_id"]=next(s["agent_id"] for s in trace["steps"] if s["step_id"]==pred)
                    row["valid_output"]=True
            except Exception as e:
                row["error"]=f"{type(e).__name__}: {e}"
            row["latency_ms"]=(time.perf_counter()-started)*1000
            row["truncated"]=any(r["truncated"] for r in row["request_records"])
            row["full_input_tokens"]=max((r["full_input_tokens"] for r in row["request_records"]),default=0)
            row["length_bucket"]="long_over_8k" if row["full_input_tokens"]>8192 else "full_within_8k"
            row["prompt_hash"]=digest([r["prompt_hash"] for r in row["request_records"]])
            if dry_run:
                for key in ("pred_step_id","pred_agent_id","valid_output"):
                    row.pop(key,None)
                row["status"]="input_audit_only"
            target.write(json.dumps(row,ensure_ascii=False)+"\n");target.flush();os.fsync(target.fileno())
            print(json.dumps(dict(trace_id=trace_id,error=row["error"],latency_ms=round(row["latency_ms"],1),dry_run=dry_run)),flush=True)
    return str(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".");ap.add_argument("--config",required=True)
    ap.add_argument("--split",required=True);ap.add_argument("--limit",type=int)
    ap.add_argument("--resume",action="store_true");ap.add_argument("--order-seed",type=int)
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    print(run(args.root,args.config,args.split,args.limit,args.resume,args.order_seed,args.dry_run))


if __name__=="__main__":main()
