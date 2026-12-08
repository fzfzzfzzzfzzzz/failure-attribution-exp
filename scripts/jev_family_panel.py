"""Rebuild the public decision panel and the separate local scoring key."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "jev_family_20261203"
REC = RESULTS / "system_one_recovery_20261202"
CAND = RESULTS / "system_one_candidate_reader_20261203"
WHO = RESULTS / "kev_unfinetuned_dev"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing artifact differs: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(data)


def dump_rows(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["dataset"], row["qid"]


def build():
    public, scoring, sources = [], [], {}

    def load(path):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
        return read(path)

    panels = [
        ("primary48", CAND / "data/dev_primary.jsonl", CAND / "data/labels/dev_primary.jsonl",
         CAND / "online/predictions.jsonl"),
        ("recovery", REC / "panel.jsonl", REC / "panel_labels.jsonl", REC / "native/predictions.jsonl"),
        ("confirmation", REC / "confirmation.jsonl", REC / "confirmation_labels.jsonl",
         REC / "confirmation_native/predictions.jsonl"),
    ]
    for panel, inputs, labels_file, predictions in panels:
        labels = {key(r): r["gold"] for r in load(labels_file)}
        native = {key(r): r for r in load(predictions)
                  if (r.get("branch") == "native" and r["panel"] == "primary") or r.get("method") == "E0"}
        for row in load(inputs):
            if row["dataset"] == "Who&When-Pro":
                continue  # Use the dedicated original-request panel for attribution.
            ids = [c["id"] for c in row["candidates"]]
            base = native[key(row)]
            assert ids == base["order"] == sorted(set(ids))
            logits = base["logits"]
            exps = [math.exp(logits[k] - max(logits.values())) for k in ids]
            assert ids[exps.index(max(exps))] == base["prediction"]
            public.append(dict(panel=panel, **{k: row[k] for k in
                               ("dataset", "qid", "evidence", "instruction", "question_id")},
                               candidates=[dict(id=c["id"], description=c["text"]) for c in row["candidates"]]))
            scoring.append(dict(panel=panel, dataset=row["dataset"], qid=row["qid"], group=row["group"],
                                gold=labels[key(row)], kev_choice=base["prediction"],
                                kev_probs=[v / sum(exps) for v in exps]))

    audit = load(RESULTS / "p3_formal_v1/input_audit.jsonl")
    native = {r["trace_id"]: r for r in load(WHO / "base_predictions.jsonl")}
    cases = {r["trace_id"]: r for r in load(WHO / "public_inputs.jsonl")}
    labels = {r["trace_id"]: r for r in load(WHO / "evaluation/dev_labels.jsonl")}
    for row in audit:
        if (row["split"] != "dev" or row["truncated"] or row["input_tokens"] > 4096
                or not 2 <= row["candidate_count"] <= 16):
            continue
        tid = row["trace_id"]
        path = ROOT / "data/processed/p3_formal_v1/dev" / (tid + ".json")
        request = json.loads(path.read_bytes())
        body_hash = hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()
        assert body_hash == row["request_sha256"] == native[tid]["request_sha256"]
        answer = native[tid]["response"]["answers"]["decisive_step"]
        question = request["questions"]["decisive_step"]
        menu = question["criteria"]
        ids = list(menu)
        assert ids == row["candidate_order"] == sorted(set(ids)) and set(ids) == set(answer["probabilities"])
        label = labels[tid]
        public.append(dict(panel="who_dev", dataset="Who&When-Pro", qid=tid, evidence=request["state"],
                           instruction=question["instructions"], question_id="decisive_step",
                           candidates=[dict(id=k, description=v) for k, v in menu.items()]))
        scoring.append(dict(panel="who_dev", dataset="Who&When-Pro", qid=tid, group=row["group_id"],
                            gold=label["benchmark_gold_steps"], joint=label["gold_steps"],
                            gold_agents=label["gold_agents"], framework=label["framework"],
                            actors={s["step_id"]: s["agent_id"] for s in cases[tid]["steps"] if s["candidate"]},
                            kev_choice=answer["choice"], kev_probs=[answer["probabilities"][k] for k in ids],
                            request_sha256=body_hash, kev_input_tokens=row["input_tokens"]))
    assert len(set(map(key, public))) == len(public) == len(scoring)
    assert Counter(r["panel"] for r in public) == dict(primary48=48, recovery=48, confirmation=96, who_dev=78)
    for item, target in zip(public, scoring, strict=True):
        ids = {c["id"] for c in item["candidates"]}
        assert key(item) == key(target) and target["gold"] and set(target["gold"]) <= ids
    dump_rows(OUT / "public.jsonl", public)
    dump_rows(OUT / "scoring_key.jsonl", scoring)
    manifest = dict(counts=dict(Counter(r["dataset"] for r in public)), files=sources,
                    public_sha256=sha(OUT / "public.jsonl"), scoring_key_sha256=sha(OUT / "scoring_key.jsonl"),
                    who_selection="all historical P3 dev, 2..16 candidates, untruncated, <=4096 Kev input tokens",
                    primary="Paired top-1 accuracy within each dataset. Who primary endpoint is step accuracy.",
                    uncertainty="95% paired percentile bootstrap at the question/task-group level within dataset.",
                    models=["jaredpalmer/kev-4b (archived)", "jgeuter/Jeff-1.1-Qwen-4B", "Cloudflare/clef-flash"])
    write(OUT / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(manifest["counts"]), manifest["public_sha256"])


if __name__ == "__main__":
    build()
