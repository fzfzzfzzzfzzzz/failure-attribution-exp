"""Compare two typed readers on compact views of the frozen field exchanges."""

import argparse
from contextlib import ExitStack
from difflib import SequenceMatcher
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import mean
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/paper_context_routing_v1/fresh"
OUTPUT = ROOT / "results/paper_laya_field_swap_20261202"
HEADER = re.compile(r"^(s\d+) \| Agent [^\n]+$", re.MULTILINE)
QUESTION = "relation"
INSTRUCTIONS = (
    "Do the recorded fields support or contradict the final answer to the task, within the scope "
    "of the evidence shown? Compare the recorded values for claims about which is greater or highest."
)
OPTIONS = {
    "A": "Support: the recorded fields agree with the final answer.",
    "B": "Contradict: the recorded fields disagree with the final answer.",
}
LAYA_REVISION = "44240c3b14f06c5559c20adeb61eb6aa89fa2007"
KEV_BASE_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
KEV_WEIGHTS = {
    "adapter_model.safetensors": "1eab589432de7447a5b52bc25fe2875f95d28429578dd4824f7523269fce8672",
    "head.pt": "8eaba2793b1f21ed2d984e7788b484a21f75df88ca0b8a176b14a3995b273bad",
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def freeze(path, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file differs: {path}")
        return
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(data)
    pending.replace(path)


def steps(state):
    headers = list(HEADER.finditer(state, state.index("Failed execution, in chronological order:")))
    return {
        match[1]: state[match.end():headers[i + 1].start() if i + 1 < len(headers) else len(state)]
        for i, match in enumerate(headers)
    }


def added_excerpt(design, short, long):
    step = design["shortened_step"]
    before, after = (steps(state)[step].splitlines() for state in (short, long))
    additions = [after[c:d] for op, _, _, c, d in SequenceMatcher(None, before, after, autojunk=False)
                 .get_opcodes() if op == "insert"]
    if design["kind"] == "asteroid":
        additions = [lines for lines in additions if lines[0] == "Other listed discoveries:"]
    extra, = additions
    excerpt = "\n".join([line.strip() for line in extra if line.strip()][:4])
    if not excerpt or excerpt in short:
        raise ValueError("The compact context must retain a distinct source excerpt")
    return excerpt


def prepare():
    source_freeze = read(SOURCE / "freeze.json")
    for name, key in (("public_plan.json", "plan"), ("design.jsonl", "design")):
        if file_sha(SOURCE / name) != source_freeze[key]:
            raise ValueError(f"The original source changed: {name}")
    source = read(SOURCE / "public_plan.json")
    requests = {row["trace_id"]: row for row in source["cases"]}
    if len(requests) != 48 or source["checkpoint"] != {
        "adapter_sha256": KEV_WEIGHTS["adapter_model.safetensors"], "head_sha256": KEV_WEIGHTS["head.pt"]
    }:
        raise ValueError("Unexpected original cohort or checkpoint")
    for entry in requests.values():
        if digest(entry["request"]) != entry["request_sha256"]:
            raise ValueError("Original request hash changed")

    rows, labels = [], []
    for design in read_lines(SOURCE / "design.jsonl"):
        tid = design["t"]
        probe = [requests[f"{tid}__{context}_table_w1_recorded"]["request"]["state"]
                 for context in ("short", "long")]
        excerpt = added_excerpt(design, *probe)
        context_title = "Adjacent page excerpt" if design["kind"] == "asteroid" else "Earlier file preview excerpt"
        task = design["question"].split("\n\n", 1)[0]
        for (family, layout), context in product(design["layouts"].items(), ("short", "long")):
            state_template = None
            final_answer = None
            for condition in ("recorded", "swapped"):
                source_id = f"{tid}__{context}_{family}_{condition}"
                entry = requests[source_id]
                text = steps(entry["request"]["state"])
                a, b = design["labels"][::1 if condition == "recorded" else -1]
                record = layout.format(a=a, b=b)
                source_text = text[f"s{design['source']:04d}"]
                answer_text = text[f"s{design['answer']:04d}"]
                if source_text.count(design["scope"] + "\n" + record) != 1:
                    raise ValueError(f"Record differs from its frozen representation: {source_id}")
                answer, = re.findall(r"^FINAL ANSWER:\s*([^\n]+)$", answer_text, re.MULTILINE)
                if final_answer is not None and answer != final_answer:
                    raise ValueError("The edited pair changed the final answer")
                final_answer = answer
                tail = ""
                if design["kind"] == "ratings":
                    tail = "\nMotels: 2.00\nRental Houses: 3.33"
                    if tail not in source_text:
                        raise ValueError("Additional rating rows were lost")
                extra = f"{context_title}:\n{excerpt}\n\n" if context == "long" else ""
                before = extra if design["kind"] != "asteroid" else ""
                after = "\n\n" + extra if extra and not before else "\n\n"
                template = f"Task:\n{task}\n\n{before}Recorded fields ({design['scope']}):\n@RECORD@{tail}{after}Final answer:\n{answer}"
                if state_template is not None and template != state_template:
                    raise ValueError("The compact pair changed something beyond the exchanged fields")
                state_template = template
                state = template.replace("@RECORD@", record)
                gold = "A" if (condition == "recorded") == (design["original"] == "support") else "B"
                for order in ("AB", "BA"):
                    q = dict(type="choice", instructions=INSTRUCTIONS, criteria={key: OPTIONS[key] for key in order})
                    request = dict(state=state, questions={QUESTION: q})
                    uid = digest(["paper-laya-field-swap-v1", source_id, order])[:20]
                    rows.append(dict(id=uid, request=request))
                    labels.append(dict(id=uid, task=design["kind"], group=design["group_id"], context=context,
                                       family=family, condition=condition, order=order, gold=gold,
                                       original_sha256=entry["request_sha256"]))

    if len(rows) != 96 or len({digest(r["request"]) for r in rows}) != 96:
        raise ValueError("Expected 24 distinct exchanges in both orders")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = OUTPUT / "requests.json"
    freeze(plan, sorted(rows, key=lambda row: row["id"]))
    freeze(OUTPUT / "design.json", dict(source_sha256=source_freeze["plan"], requests_sha256=file_sha(plan),
                                       prepare_sha256=file_sha(Path(__file__)), cases=labels))
    print(f"Frozen {len(rows)} requests; SHA-256 {file_sha(plan)}")


def probability(logits, temperature):
    by_key = dict(zip(logits, logits.values(), strict=True))
    highest = max(by_key.values())
    exp = {key: math.exp((score - highest) / temperature) for key, score in by_key.items()}
    total = sum(exp.values())
    return {key: score / total for key, score in exp.items()}


def laya_reader(args, _stack):
    import torch
    import laya
    from laya.common import QTYPES, encode_text, render_options, temp_bucket

    torch.set_num_threads(4)
    agent = laya.load(str(args.weights), device="cpu")
    if args.weights.name != LAYA_REVISION or agent.cfg["max_len"] != 512 or agent.device.type != "cpu":
        raise ValueError("Unexpected Laya checkpoint or runtime")
    qt = QTYPES["choice"]
    temperature = agent.temperature_by_options.get(temp_bucket(qt, 2), agent.temperature[qt])
    captured = []
    decode_answers = agent._decode_answers

    def observe(logits, act, items, ids, internal, offset, lang=None):
        captured.append((logits[offset, :2].tolist(), items[0]))
        return decode_answers(logits, act, items, ids, internal, offset, lang)

    agent._decode_answers = observe

    def infer(request):
        state, questions = request["state"], request["questions"]
        menu = questions[QUESTION]["criteria"]
        raw = agent.predict(state, questions)["answers"][QUESTION]
        (scores, encoded), = captured
        captured.clear()
        ids, markers = encoded["ids"], encoded["markers"]
        state_ids = encode_text(agent.tok, state, add_special_tokens=False)["input_ids"]
        if ids[-len(state_ids)-1:] != state_ids + [agent.tok.sep_token_id]:
            raise ValueError("Laya truncated or rewrote the state")
        ends = markers[1:] + [len(ids) - len(state_ids) - 2]
        options = render_options(agent._to_internal(questions[QUESTION]))
        for option, start, end in zip(options, markers, ends, strict=True):
            option_ids = encode_text(agent.tok, " " + option, add_special_tokens=False)["input_ids"]
            if ids[start:end] != [agent.tok.mask_token_id, *option_ids]:
                raise ValueError("Laya truncated or reordered an option")
        values = dict(zip(menu, scores, strict=True))
        probs = probability(values, temperature)
        if list(raw["probabilities"]) != list(menu) or any(
                abs(raw["probabilities"][key] - probs[key]) > 0.000051 for key in menu):
            raise ValueError("Captured logits do not match Laya's native response")
        return dict(logits=values, probabilities=probs, choice=raw["choice"], tokens=len(ids),
                    ids_sha256=digest(ids), options=list(menu))

    weights = {str(path.relative_to(args.weights)): file_sha(path) for path in sorted(args.weights.rglob("*"))
               if path.is_file()}
    return infer, dict(checkpoint=LAYA_REVISION, model="convaiinnovations/laya", weights=weights,
                       device="cpu", dtype=str(next(agent.model.parameters()).dtype),
                       temperature=temperature, laya=version("laya"), torch=str(torch.__version__),
                       transformers=version("transformers"))


def kev_reader(args, stack):
    project = args.project.resolve()
    cache = project / ".cache/huggingface"
    physical_gpu = str(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=physical_gpu, HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", KEV_DTYPE="bf16",
                      KEV_BACKEND="torch", KEV_ATTN="sdpa", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1",
                      KEV_TRUNCATE_STATES="0", KEV_LORA_SCALE="1")
    import fcntl

    lock = stack.enter_context((project / f".cache/p2_gpu{physical_gpu}.lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    uuid, utilization = subprocess.check_output(
        ["nvidia-smi", "-i", physical_gpu, "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True).strip().split(", ")

    def check_gpu():
        usage = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                                        text=True)
        foreign = [line for line in usage.splitlines() if line.startswith(uuid + ",") and
                   line.split(",")[1].strip() != str(os.getpid())]
        if foreign:
            raise RuntimeError(f"GPU {physical_gpu} is in use: {foreign}")

    check_gpu()
    if int(utilization):
        raise RuntimeError(f"GPU {physical_gpu} is active")
    if any(file_sha(args.weights / name) != sha for name, sha in KEV_WEIGHTS.items()):
        raise ValueError("The Kev adapter or pointer differs from the original checkpoint")
    sys.path[:0] = [str(project / "vendor/kev"), str(project / "scripts")]
    import torch
    from kev import api, checkpoint, model as native_model
    from kev_deletion_pilot_infer import native_evaluator

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckpt = checkpoint.Checkpoint(str(args.weights))
    if ckpt.meta.base_revision != KEV_BASE_REVISION:
        raise ValueError("The Kev base revision differs from the original checkpoint")
    tokenizer, model = ckpt.load("cuda", checkpoint.LoadOptions.from_env())
    if (model.training or not model.hybrid or model.option_isolation or model.head.temperature != 1
            or next(model.lm.parameters()).dtype != torch.bfloat16 or model.head.q.weight.dtype != torch.float32):
        raise ValueError("Unexpected Kev scoring path")
    evaluate = native_evaluator(tokenizer, model, stack)

    def infer(request):
        check_gpu()
        q = request["questions"][QUESTION]
        menu = q["criteria"]
        logits, encoded = evaluate(dict(state=request["state"], instructions=q["instructions"],
                                        question_id=QUESTION), menu)
        return dict(logits=logits, probabilities=probability(logits, 1), choice=max(logits, key=logits.get),
                    tokens=len(encoded["ids"]), ids_sha256=digest(encoded["ids"]), options=list(menu))

    return infer, dict(checkpoint=args.weights.name, base_revision=KEV_BASE_REVISION, weights=KEV_WEIGHTS, gpu=uuid,
                       device=torch.cuda.get_device_name(), dtype="BF16 backbone, FP32 pointer", temperature=1,
                       torch=str(torch.__version__), transformers=version("transformers"), peft=version("peft"),
                       native={Path(module.__file__).name: file_sha(Path(module.__file__))
                               for module in (api, checkpoint, native_model)})


def run(args):
    plan = read(args.plan)
    if len(plan) != 96 or len({row["id"] for row in plan}) != 96:
        raise ValueError("Unexpected plan membership")
    with ExitStack() as stack:
        loader = laya_reader if args.model == "laya" else kev_reader
        infer, metadata = loader(args, stack)
        print(f"Loaded {args.model} on {metadata['device']}", flush=True)
        predictions = []
        for index, row in enumerate(plan, 1):
            request = row["request"]
            start = time.perf_counter()
            output = infer(request)
            predictions.append(dict(id=row["id"], request_sha256=digest(request),
                                    seconds=time.perf_counter() - start, **output))
            if index % 24 == 0:
                print(f"{args.model} {index}/{len(plan)}", flush=True)
    freeze(args.output, dict(model=args.model, host=socket.gethostname(), runtime=metadata,
                             requests_sha256=file_sha(args.plan), runner_sha256=file_sha(Path(__file__)),
                             predictions=predictions))


def score():
    plan = OUTPUT / "requests.json"
    requests = {row["id"]: row["request"] for row in read(plan)}
    design = read(OUTPUT / "design.json")
    cases = {row["id"]: row for row in design["cases"]}
    if requests.keys() != cases.keys() or design["requests_sha256"] != file_sha(plan):
        raise ValueError("Request plan and labels differ")

    all_predictions = {}
    for model in ("laya", "kev"):
        run = read(OUTPUT / f"{model}.json")
        predictions = {row["id"]: row for row in run["predictions"]}
        if (run["model"] != model or run["requests_sha256"] != design["requests_sha256"]
                or predictions.keys() != cases.keys() or len(run["predictions"]) != 96):
            raise ValueError("Incomplete or unmatched prediction set")
        for uid, row in predictions.items():
            if (row["request_sha256"] != digest(requests[uid]) or row["options"] != list(cases[uid]["order"])
                    or row["choice"] != max(row["logits"], key=row["logits"].get)
                    or not all(math.isfinite(n) for n in row["logits"].values())):
                raise ValueError("Input hash, rendered option order or decoded choice differs")
        all_predictions[model] = predictions

    pairs = {}
    for uid, case in cases.items():
        key = (case["task"], case["group"], case["context"], case["family"])
        pairs.setdefault(key, {})[case["gold"], case["order"]] = uid
    details = []
    for (task, group, context, family), pair in sorted(pairs.items()):
        if len(pair) != 4:
            raise ValueError("Each field exchange must have both evidence states in both orders")
        result = {}
        for model, predictions in all_predictions.items():
            positions = lambda gold, order: predictions[pair[gold, order]]
            if any(positions(gold, "AB")["ids_sha256"] == positions(gold, "BA")["ids_sha256"] for gold in OPTIONS):
                raise ValueError("Reversing options had no effect on the rendered inputs")
            orders = {}
            for order in ("AB", "BA"):
                a, b = positions("A", order), positions("B", order)
                delta = a["probabilities"]["A"] - b["probabilities"]["A"]
                orders[order] = dict(support=a["choice"], conflict=b["choice"], delta_p_support=delta,
                                     p_support_on_support=a["probabilities"]["A"],
                                     p_support_on_conflict=b["probabilities"]["A"],
                                     input_support=pair["A", order], input_conflict=pair["B", order])
            changed = sum(positions(gold, "AB")["choice"] != positions(gold, "BA")["choice"] for gold in OPTIONS)
            result[model] = dict(orders=orders, order_flips=changed)
        details.append(dict(task=task, group=group, context=context, family=family, models=result))

    def summarize(rows, model):
        scored = [row["models"][model] for row in rows]

        def counts(order):
            cells = [row["orders"][order] for row in scored]
            return dict(correct_flips=sum((x["support"], x["conflict"]) == ("A", "B") for x in cells),
                        reverse_flips=sum((x["support"], x["conflict"]) == ("B", "A") for x in cells),
                        both_support=sum(x["support"] == x["conflict"] == "A" for x in cells),
                        both_conflict=sum(x["support"] == x["conflict"] == "B" for x in cells),
                        positive_delta=sum(x["delta_p_support"] > 0.0001 for x in cells),
                        mean_delta_p_support=mean(x["delta_p_support"] for x in cells))

        return dict(pairs=len(rows), states=2 * len(rows), order_flips=sum(row["order_flips"] for row in scored),
                    correct_in_both_orders=sum(all((x["support"], x["conflict"]) == ("A", "B")
                                                   for x in row["orders"].values()) for row in scored),
                    AB=counts("AB"), BA=counts("BA"))

    summary = {}
    for model, predictions in all_predictions.items():
        tokens = [row["tokens"] for row in predictions.values()]
        summary[model] = dict(total=summarize(details, model),
                              by_task={task: summarize([r for r in details if r["task"] == task], model)
                                       for task in sorted({r["task"] for r in details})},
                              input_tokens_range=[min(tokens), max(tokens)])
    freeze(OUTPUT / "summary.json", dict(models=summary, pairs=details, requests_sha256=file_sha(plan)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prepare")
    commands.add_parser("score")
    runner = commands.add_parser("run")
    runner.add_argument("model", choices=("laya", "kev"))
    runner.add_argument("--plan", type=Path, required=True)
    runner.add_argument("--weights", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--project", type=Path)
    runner.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        run(args)
    elif args.mode == "prepare":
        prepare()
    else:
        score()
