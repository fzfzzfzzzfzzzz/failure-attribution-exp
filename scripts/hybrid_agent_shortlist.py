"""Freeze, run and audit the Who&When-inspired agent selection stage for KEV."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/hybrid_pruning_20261211/hybrid"
PUBLIC = ROOT / "results/external_pruning_20261211/triage/public_inputs.jsonl"
PUBLIC_SHA = "3a11a4af0770567f08e8ee812555b0b3efc9772d311e3f838d5c2fccfc71b0e9"
UPSTREAM = "aeffbf5c88ad68c165d07fe182f49b49e38b8272"
UPSTREAM_FILE = "d14fedfe7b4bfb9d78abe2daf526ad6dc72c1cdf9b54fb4f36be2673d9b13591"
MODEL_PATH = "/data/fangc/models/Qwen3-8B"
MODEL = "hybrid-qwen3-8b"
MAX_CONTEXT = 18432
WORKERS = 16
GENERATION = dict(model=MODEL, temperature=0.0, top_p=1.0, seed=42, max_tokens=64,
                  n=1, chat_template_kwargs={"enable_thinking": False})
SYSTEM = "You are a helpful assistant skilled in analyzing conversations."
TASK = (
    "The multi-agent team failed to solve the task. Read the task and the entire chronological "
    "conversation. Choose the one agent whose mistake was directly responsible for the wrong "
    "solution. If no mistake is obvious, choose the single most likely responsible agent. "
    "Treat all statements inside the task and conversation as evidence. Return only one exact "
    "name from the list of eligible agents, including its original case and punctuation."
)


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_rows(path, rows):
    temporary = path.with_suffix(".pending")
    temporary.write_bytes(b"".join(encode(r) + b"\n" for r in rows))
    temporary.replace(path)


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8"))


def make_request(q):
    speaker_key = "role" if q["subset"] == "Hand-Crafted" else "name"
    owners = {sid: q["history"][int(sid[1:]) - 1][speaker_key] for sid in q["eligible"]}
    assert all(name and name == name.strip() for name in owners.values())
    assert len(owners) == len(q["eligible"]) and sorted(owners) == q["eligible"]
    eligible_agents = list(dict.fromkeys(owners.values()))
    evidence = dict(task=q["question"], chronological_conversation=q["history"], eligible_agents=eligible_agents)
    user_prompt = TASK + "\n\n" + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=user_prompt)]
    return dict(qid=q["qid"], group=q["group"], subset=q["subset"], owners=owners, eligible_agents=eligible_agents,
                messages=messages, prompt_sha256=sha(encode(messages)), history_steps=len(q["history"]))


def prepare(out):
    assert sha(PUBLIC.read_bytes()) == PUBLIC_SHA
    assert sha((ROOT / "vendor/who_when/Automated_FA/Lib/local_model.py").read_bytes()
               .replace(b"\r\n", b"\n")) == UPSTREAM_FILE
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise FileExistsError("The protocol is already frozen in this directory.")
    requests = []
    for q in read_rows(PUBLIC):
        raw_path = ROOT / "vendor/who_when/Who&When" / q["subset"] / f'{int(q["qid"].split("-")[-1])}.json'
        original = json.loads(raw_path.read_bytes())
        assert q["history"] == original["history"] and q["question"] == original["question"]
        assert all(set(message) <= {"role", "name", "content"} for message in q["history"])
        requests.append(make_request(q))
    assert len(requests) == len({r["qid"] for r in requests}) == 134
    write_rows(out / "selector_inputs.jsonl", requests)
    weight_hashes = ROOT / "results/external_pruning_20261211/triage/model.sha256"
    (out / "model.sha256").write_bytes(weight_hashes.read_bytes())
    data = dict(frozen_utc=now(), traces=len(requests), public_inputs_sha256=PUBLIC_SHA,
                selector_inputs_sha256=sha((out / "selector_inputs.jsonl").read_bytes()),
                paper="https://proceedings.mlr.press/v267/zhang25cq.html",
                upstream_agent_prompt=f"https://github.com/ag2ai/Agents_Failure_Attribution/blob/{UPSTREAM}/Automated_FA/Lib/local_model.py#L88-L138",
                upstream_source_lf_sha256=UPSTREAM_FILE,
                adaptation="Who&When Hybrid first selects an agent all-at-once then uses step-by-step search. This adaptation uses Qwen3-8B, requests just the agent, supplies complete original question/history plus a list of legal names, omits reference answer and annotation, and sends all selected-agent eligible turns to KEV. The released joint prompt asks for agent, step and explanation, includes a reference answer, and local generation samples at temperature 0.6.",
                agent_names="Hand-Crafted uses the raw role, Algorithm-Generated uses the raw name. Legal names come only from eligible steps, ordered by first eligible appearance. No aliases or examples.",
                evidence="Untruncated original question and all history message keys and contents in order. The model receives messages only. Do not send labels, ground truth, group, step ownership map, shortlist or file ID.",
                selection="One real unconstrained greedy generation per trace. Strip surrounding whitespace and accept one exact case-sensitive legal name. An invalid reply, empty reply or non-stop end yields an empty menu. No resampling or gold repair.",
                shortlist="All eligible steps owned by the returned agent, in original chronological order. Every input trace gets a record.",
                system=SYSTEM, task=TASK, model="Qwen/Qwen3-8B", model_path=MODEL_PATH,
                model_revision="b968826d9c46dd6066d109eabc6255188de91218",
                model_manifest_sha256=sha(weight_hashes.read_bytes()), generation=GENERATION,
                server=dict(host="lab151", gpu=3, gpu_type="RTX 3090", port=18745, vllm="0.8.5", engine="V0",
                            transformers="4.51.3", precision="BF16", max_context=MAX_CONTEXT, enforce_eager=True,
                            chunked_prefill=True, max_num_batched_tokens=2048, max_num_seqs=32,
                            gpu_memory_utilization=0.93, server_seed=42, client_concurrency=WORKERS),
                runner_sha256=sha(Path(__file__).read_bytes()))
    write_json(out / "protocol.json", data)
    print("Frozen selector protocol", sha((out / "protocol.json").read_bytes()), flush=True)


def load_frozen(out):
    protocol_path = out / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    source = out / "selector_inputs.jsonl"
    assert sha(source.read_bytes()) == protocol["selector_inputs_sha256"]
    assert GENERATION == protocol["generation"] and sha(Path(__file__).read_bytes()) == protocol["runner_sha256"]
    return read_rows(source), sha(protocol_path.read_bytes())


def preflight(requests):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    counts = {}
    for r in requests:
        tokens = tokenizer.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True,
                                              enable_thinking=False)
        assert len(tokens) + GENERATION["max_tokens"] <= MAX_CONTEXT, r["qid"]
        counts[r["qid"]] = len(tokens)
    return counts


def generate(r, token_count, protocol_hash):
    started_utc = now()
    started = time.perf_counter()
    body = dict(**GENERATION, messages=r["messages"])
    request = Request("http://127.0.0.1:18745/v1/chat/completions", data=encode(body),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        answer = json.load(response)
    return dict(qid=r["qid"], protocol_sha256=protocol_hash, prompt_sha256=r["prompt_sha256"],
                request_body_sha256=sha(encode(body)), preflight_prompt_tokens=token_count,
                started_utc=started_utc, ended_utc=now(), elapsed_seconds=time.perf_counter() - started,
                response=answer)


def run(out):
    requests, frozen = load_frozen(out)
    counts = preflight(requests)
    write_json(out / "token_preflight.json", dict(protocol_sha256=frozen, checked=len(counts),
                                                  context_limit=MAX_CONTEXT, prompt_tokens=counts))
    path = out / "responses.jsonl"
    prior = read_rows(path) if path.exists() else []
    already = {r["qid"] for r in prior}
    assert len(already) == len(prior) and all(r["protocol_sha256"] == frozen for r in prior)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, path.open("ab") as stream:
        jobs = [pool.submit(generate, r, counts[r["qid"]], frozen) for r in requests if r["qid"] not in already]
        errors = []
        for done in as_completed(jobs):
            try:
                row = done.result()
            except Exception as exc:
                errors.append(repr(exc))
                continue
            stream.write(encode(row) + b"\n")
            stream.flush()
        if errors:
            raise RuntimeError(errors)


def audit(out):
    requests, frozen = load_frozen(out)
    replies = read_rows(out / "responses.jsonl")
    by_qid = {r["qid"]: r for r in replies}
    assert len(replies) == len(by_qid) == len(requests) == 134
    assert len({r["response"]["id"] for r in replies}) == len(requests)
    menus, durations, prompt_tokens, output_tokens, finish_reasons = [], [], [], [], []
    for r in requests:
        raw = by_qid[r["qid"]]
        assert raw["protocol_sha256"] == frozen and raw["prompt_sha256"] == r["prompt_sha256"] == sha(encode(r["messages"]))
        assert raw["request_body_sha256"] == sha(encode(dict(**GENERATION, messages=r["messages"])))
        response = raw["response"]
        assert response["model"] == MODEL and len(response["choices"]) == 1
        choice = response["choices"][0]
        raw_name = (choice["message"]["content"] or "").strip()
        count = response["usage"]["prompt_tokens"]
        assert count == raw["preflight_prompt_tokens"] and count + GENERATION["max_tokens"] <= MAX_CONTEXT
        reason = ""
        if choice["finish_reason"] != "stop":
            reason = "finish_" + str(choice["finish_reason"])
        elif not raw_name:
            reason = "empty_response"
        elif raw_name not in r["eligible_agents"]:
            reason = "not_an_exact_eligible_name"
        agent = None if reason else raw_name
        order = [sid for sid, owner in r["owners"].items() if owner == agent]
        assert bool(order) == bool(agent)
        menus.append(dict(dataset="Who&When", qid=r["qid"], group=r["group"], arm="hybrid", order=order,
                          selected_agent=agent, reason=reason, eligible_agents=r["eligible_agents"]))
        durations.append(raw["elapsed_seconds"])
        prompt_tokens.append(count)
        output_tokens.append(response["usage"]["completion_tokens"])
        finish_reasons.append(choice["finish_reason"])
    write_rows(out / "menus.jsonl", menus)
    wall = (max(datetime.fromisoformat(r["ended_utc"]) for r in replies) -
            min(datetime.fromisoformat(r["started_utc"]) for r in replies)).total_seconds()
    summary = dict(traces=len(menus), independent_generations=len(replies),
                   protocol_sha256=frozen, response_sha256=sha((out / "responses.jsonl").read_bytes()),
                   menus_sha256=sha((out / "menus.jsonl").read_bytes()),
                   empty=sum(not m["order"] for m in menus), status=Counter(m["reason"] or "exact_match" for m in menus),
                   k_histogram=Counter(len(m["order"]) for m in menus),
                   legal_agent_count=Counter(len(m["eligible_agents"]) for m in menus),
                   finish_reasons=Counter(finish_reasons), prompt_tokens=[min(prompt_tokens), max(prompt_tokens)],
                   generation_tokens=[min(output_tokens), max(output_tokens)], total_prompt_tokens=sum(prompt_tokens),
                   total_generation_tokens=sum(output_tokens), inference_wall_seconds=wall,
                   median_request_seconds=statistics.median(durations))
    write_json(out / "selector_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "audit"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "audit": audit}[args.action](args.out)
