"""Load the original, unmerged KEV-4B full-menu baseline without labels.

The Pro API recorded four-decimal probabilities. Their natural logs preserve
the archived choice (checked for every row), but are not the original logits.
Who&When has unrounded pre-softmax logits from the D native forward. Neither
source simulates a new forward on a reordered or shortened menu.
"""
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "research/loop_isolation_20261213/frozen"
RESULTS = ROOT / "results"
D = RESULTS / "pruning_abcd_20261213/D"
ZS = RESULTS / "p3_formal_v1/evaluation/zs_unmerged"
PROTOCOL = "bf763ea5f4df3ddd49e2f0da5582d2303788912edadef9bb9686dd2bdecd6898"
SOURCES = {
    "dev": (RESULTS / "kev_unfinetuned_dev/base_predictions.jsonl",
            "f205c245827b2ee8fe35f049bef3aa36163bb6385362778e67a8352a9a0dc215"),
    "test": (ZS / "test/predictions.jsonl",
             "57e29a37810cc4798bf3ea59f07a12c4a7c91ab655828b32d3244d5aa8460b1b"),
    "framework_holdout": (ZS / "framework_holdout/predictions.jsonl",
                          "b4444edbb7d977d5499bd4739d53d1493cfe5d1faf56d4ce69ae153534128771"),
}
D_SEALS = (
    "3cb932eee651bb643b9f6af8d655b20cb60400cfbd46b99a99af385a29deb0bf",
    "92486110efbe2bdc4859c14b9684fcf3d99457b726a27860f51f9f0278cf46c6",
)


def _checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")
    return raw


def _rows(path, expected):
    return map(json.loads, _checked(path, expected).splitlines())


def _pro(split, inputs, checkpoint):
    out = {}
    for row in _rows(*SOURCES[split]):
        qid = row["trace_id"]
        if qid not in inputs:  # Six development rows were excluded before training.
            continue
        x = inputs[qid]
        body = dict(model="kev-4b", state=x["state"], questions={
            x["question_id"]: dict(type="choice", instructions=x["instruction"], criteria=x["menu"])
        })
        # Match the exact order-sensitive serialization used by scripts/p2_common.py.
        digest = sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
        key = "request_sha256" if split == "dev" else "public_request_sha256"
        response = row["response"]
        identity = response["provenance"]["checkpoint_identity"]
        want = dict(tag="zs_unmerged", merge=False, temperature=1.,
                    base_revision=checkpoint["base_revision"], init_revision=checkpoint["revision"],
                    adapter_sha256=checkpoint["weights"]["adapter_model.safetensors"],
                    head_sha256=checkpoint["weights"]["head.pt"])
        if row[key] != digest or any(identity[k] != v for k, v in want.items()):
            raise ValueError(f"Native request or checkpoint differs for {qid}")
        answer = response["answers"][x["question_id"]]
        p = answer["probabilities"]
        if list(p) != list(x["menu"]) or max(p, key=p.get) != answer["choice"] or qid in out:
            raise ValueError(f"Native choice, order or ID mismatch for {qid}")
        out[qid] = [math.log(p[k]) for k in x["menu"]]
    return out


def _ww(inputs, protocol):
    for row in _rows(D / "inputs.jsonl", protocol["D"]):
        qid = row["qid"]
        row.pop("short")
        if dict(row, split="ww") != inputs[qid] or list(row["menu"]) != list(inputs[qid]["menu"]):
            raise ValueError(f"D request differs for {qid}")
    out = {}
    for index, digest in enumerate(D_SEALS):
        path = D / f"gpu/shard{index:02}.json"
        seal = json.loads(_checked(path, digest))
        expected = dict(protocol["checkpoint"], inputs=protocol["D"], index=index)
        if any(seal["identity"][k] != v for k, v in expected.items()):
            raise ValueError(f"D identity mismatch for {path}")
        for row in _rows(path.with_suffix(".jsonl"), seal["sha256"]):
            qid = row["qid"]
            view = row["views"]["full"]
            scores = view["native"]["logits"]
            order = list(inputs[qid]["menu"])
            if (qid in out or view["order"] != order or len(scores) != len(order)
                    or order[scores.index(max(scores))] != view["native"]["choice"]):
                raise ValueError(f"D native choice, order or ID mismatch for {qid}")
            out[qid] = scores
    return out


def load_native(split: str) -> dict[str, list[float]]:
    """Return full-menu scores keyed by qid in the frozen candidate order."""
    if split not in (*SOURCES, "ww"):
        raise ValueError(f"No full native baseline for {split!r}")
    protocol = json.loads(_checked(FROZEN / "protocol.json", PROTOCOL))
    inputs = {x["qid"]: x for x in _rows(FROZEN / "inputs.jsonl", protocol["inputs"])
              if x["split"] == split}
    out = _ww(inputs, protocol) if split == "ww" else _pro(split, inputs, protocol["checkpoint"])
    if out.keys() != inputs.keys() or len(out) != protocol["counts"][split]:
        raise ValueError(f"Incomplete native baseline for {split}")
    if not all(math.isfinite(z) for scores in out.values() for z in scores):
        raise ValueError(f"Non-finite scores for {split}")
    return out


if __name__ == "__main__":
    for name in (*SOURCES, "ww"):
        print(name, len(load_native(name)), "raw logits" if name == "ww" else "log rounded probabilities")
