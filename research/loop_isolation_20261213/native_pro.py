"""Match archived native KEV-4B predictions to the public F/G prompts, offline.

Read no evaluation labels or evaluated metrics. The only model-related operation
is tokenizing the public requests with the pinned local base tokenizer.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import tokenizers


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P3 = ROOT / "results/p3_formal_v1"
DEV = ROOT / "results/kev_unfinetuned_dev"
PUBLIC = ROOT / "data/processed/p3_formal_v1"
FROZEN = HERE / "frozen"
SIZES = {"dev": 134, "test": 132, "framework_holdout": 279}
TAG = "zs_unmerged"
QUESTION = "decisive_step"
DELIVERY = ROOT / "results/p3-formal-f26955990452-files.json"
P3_DIGEST = "7ad62ef39c47349ddb05ba188d7a11e0175d6b2366321ff13f87d2399f34015b"
F_DIGEST = "bf763ea5f4df3ddd49e2f0da5582d2303788912edadef9bb9686dd2bdecd6898"
SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw


def lines(raw):
    return [json.loads(x) for x in raw.splitlines()]


def tokenizer_for(p3, checkpoint, audit):
    # kev.checkpoint loads the base tokenizer. The adapter directory contains a different copy.
    path = ROOT / p3["prompt_config"]["tokenizer_json"]
    assert path.parent.name == checkpoint["base_revision"]
    raw = checked(path, "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927")
    tok = tokenizers.Tokenizer.from_str(raw.decode())
    markers = [tok.token_to_id(k) for k in SPECIAL]
    assert len(set(markers)) == 5 and None not in markers
    state, question, begin, end, decide = markers
    audit["tokenizer"] = dict(file=path.relative_to(ROOT).as_posix(), sha256=sha(raw),
                              version=tokenizers.__version__, specials=dict(zip(SPECIAL, markers)))

    def text(value):
        assert isinstance(value, str)
        value = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", value)
        return tok.encode(value, add_special_tokens=False).ids

    def encode(x):
        # Mirror kev.api.to_record and kev.model.encode for a single string-valued choice.
        ids = [state, *text(x["state"]), question, *text(x["instruction"])]
        for k, desc in x["menu"].items():
            assert isinstance(desc, str)
            ids.extend([begin, *text(f"{k}: {desc}" if desc else k), end])
        return ids + [decide]

    return encode


def frozen_inputs(audit):
    protocol = json.loads(checked(FROZEN / "protocol.json", F_DIGEST))
    ck = protocol["checkpoint"]
    assert ck["head"] == "fp32" and ck["precision"] == "torch.bfloat16"
    assert ck["attention"] == "sdpa" and not ck["merge"] and not ck["fused"]
    for part, folder in (("scripts", "scripts"), ("vendor", "vendor/kev/kev")):
        for name, expected in ck[part].items():
            checked(ROOT / folder / name, expected)
    checked(HERE / "extract.py", protocol["extract"])
    checked(ROOT / "models/kev-4b/head.pt", ck["weights"]["head.pt"])
    packed = lines(checked(FROZEN / "inputs.jsonl", protocol["inputs"]))
    assert len(packed) == protocol["n"] == len({x["qid"] for x in packed})
    assert Counter(x["split"] for x in packed) == protocol["counts"]
    # The Pro partitions precede train in each shard. Only their prompt metadata is needed.
    # Commit the matched projection so ongoing train extraction cannot change this audit.
    metadata, shard_hashes = {}, {}
    for i in range(3):
        path = FROZEN / f"part{i:02}.jsonl"
        seal = json.loads(path.with_suffix(".json").read_bytes())
        identity = seal["identity"]
        assert (identity["index"], identity["shards"], identity["protocol"]) == (i, 3, F_DIGEST)
        assert all(identity["meta"][k] == v for k, v in ck.items())
        assert identity["meta"]["device"] == "NVIDIA GeForce RTX 3090" and identity["meta"]["cuda"] == "12.4"
        if "sha256" in seal:
            checked(path, seal["sha256"])
        projection = []
        with path.open("rb") as stream:
            for x in packed[i::3]:
                if x["split"] == "train":
                    break
                line = stream.readline()
                if x["split"] not in SIZES:
                    continue
                row = json.loads(line)
                assert (row["qid"], row["split"], row["order"]) == (x["qid"], x["split"], list(x["menu"]))
                item = {k: row[k] for k in ("qid", "split", "order", "tokens", "hash")}
                metadata[x["qid"]] = item
                projection.append(item)
        shard_hashes[path.name] = dict(rows=len(projection), input_metadata_sha256=digest(projection))
    assert Counter(r["split"] for r in metadata.values()) == SIZES
    audit["frozen"] = dict(protocol_sha256=F_DIGEST, packed_sha256=protocol["inputs"],
                           checkpoint=ck, prompt_projections=shard_hashes)
    return ck, {x["qid"]: x for x in packed if x["split"] in SIZES}, metadata


def p3_inputs(audit):
    delivered = json.loads(checked(DELIVERY, "87f222ba86674912980e88597cc0d7bb8b60c82dbbfa3e43aa6a16351c31d2b8"))
    assert delivered["protocol_hash"] == P3_DIGEST
    index = {r["path"]: r["sha256"] for r in delivered["files"]}
    audit["delivery_files"] = {}

    def original(path):
        name = path.relative_to(ROOT).as_posix()
        audit["delivery_files"][name] = index[name]
        return checked(path, index[name])

    p3 = json.loads(original(ROOT / "data/splits/p3_formal_v1_freeze.json"))
    assert digest(p3) == P3_DIGEST
    scripts = ("p3f_common", "p3f_prepare", "p3f_contract", "p3f_train", "p3f_serve", "p3f_worker",
               "p3f_run", "p3f_score", "p3_common", "prepare_p3_pilot", "train_p3_native", "run_p2", "p2_common")
    assert digest({f"{s}.py": sha((ROOT / f"scripts/{s}.py").read_bytes()) for s in scripts}) == p3["source_hash"]
    rows = lines(original(P3 / "input_audit.jsonl"))
    assert digest(rows) == p3["input_audit_hash"]
    by_id = {r["trace_id"]: r for r in rows}
    assert len(rows) == len(by_id)
    return p3, by_id, original


def native_rows(split, p3, original, info):
    ids = p3["splits"][split]
    kernel_hash = None
    if split == "dev":
        # The formal held-out run has no dev predictions. This separate cache records
        # the same complete checkpoint identity and request hashes for all 140 dev rows.
        path = DEV / "base_predictions.jsonl"
        manifest = json.loads((DEV / "public_manifest.json").read_bytes())
        assert manifest["base_sha256"] == "f205c245827b2ee8fe35f049bef3aa36163bb6385362778e67a8352a9a0dc215"
        raw = checked(path, manifest["base_sha256"])
        assert len(ids) == manifest["traces"] == 140
    else:
        directory = P3 / "evaluation" / TAG / split
        path = directory / "predictions.jsonl"
        raw = original(path)
        run = json.loads(original(directory / "run_manifest.json"))
        assert (run["tag"], run["split"], run["protocol_hash"], run["trace_ids"]) == (TAG, split, P3_DIGEST, ids)
        kernel_hash = run["kernel_hash"]
        status = json.loads(original(directory / "completed.json"))
        assert status["protocol_hash"] == P3_DIGEST and status["status"] == "completed_actual_attempts"
        assert status["attempted"] == status["valid"] == status["scheduled"] == len(ids)
        assert status["retry_count"] == status["invalid"] == 0
        service = json.loads(original(directory / "service_metadata.json"))["models"][0]
        assert service["backend"] == "torch" and service["base"] == "Qwen/Qwen3.5-4B-Base"
        assert service["dtype"] == "bfloat16" and service["temperature"] == 1.0
        assert service["device"] == "cuda" and not service["truncate_states"] and service["prefix_cache"]["size"] == 0
    rows = lines(raw)
    assert [r["trace_id"] for r in rows] == ids and len(set(ids)) == len(ids)
    info.update(source=path.relative_to(ROOT).as_posix(), source_sha256=sha(raw), archived=len(ids))
    return {r["trace_id"]: r for r in rows}, kernel_hash


def backend(response, p3, ck, kernel_hash, audit):
    prov = response["provenance"]
    identity = prov["checkpoint_identity"]
    kernel = prov["kernel_environment"]
    assert prov["model_revision"] == "formal-p3@" + digest(identity)
    assert identity["tag"] == TAG and identity["source_hash"] == p3["source_hash"]
    assert identity["protocol_hash"] == P3_DIGEST and identity["init_revision"] == ck["revision"]
    assert identity["base_revision"] == ck["base_revision"] and identity["checkpoint"].endswith("/" + ck["revision"])
    assert identity["head_sha256"] == ck["weights"]["head.pt"]
    assert identity["adapter_sha256"] == ck["weights"]["adapter_model.safetensors"]
    assert identity["merge"] == kernel["merge"] == ck["merge"]
    assert identity["temperature"] == kernel["temperature"] == 1.0
    assert kernel_hash is None or digest(kernel) == kernel_hash
    assert all(kernel["packages"][k] == v for k, v in ck["packages"].items())
    assert kernel["gpu"] == "NVIDIA GeForce RTX 3090" and kernel["cuda"] == "12.4"
    assert "torch." + kernel["dtype"] == ck["precision"]
    assert kernel["attention"] == ck["attention"] and kernel["fused"] == ck["fused"]
    assert not kernel["cuda_graphs"] and not kernel["prefix_cache"]
    assert kernel["tf32_matmul"] is False and kernel["tf32_cudnn"] is True
    assert audit.setdefault("checkpoint_identity", identity) == identity
    common = {k: v for k, v in kernel.items() if k != "isolation"}
    assert audit.setdefault("native_kernel_except_process_isolation", common) == common
    return kernel["isolation"]


def match(x, row, public, frozen, encode):
    split, qid, order = x["split"], x["qid"], list(x["menu"])
    req = json.loads((PUBLIC / split / f"{qid}.json").read_bytes())
    expected = dict(model="kev-4b", state=x["state"], questions={
        QUESTION: dict(type="choice", instructions=x["instruction"], criteria=x["menu"])})
    assert x["question_id"] == QUESTION and req == expected
    assert list(req["questions"][QUESTION]["criteria"]) == order
    assert row["trace_id"] == public["trace_id"] == qid == frozen["qid"]
    assert public["split"] == split and public["prompt_version"] == "v3"
    assert public["candidate_count"] == len(order) and public["candidate_order"] == order
    # Same order-sensitive body hash used by p2_common.body_hash and p3f_worker.
    body_hash = sha(json.dumps(req, ensure_ascii=False).encode())
    assert body_hash == public["request_sha256"]
    response = row["response"]
    assert response["model"] == req["model"] and list(response["answers"]) == [QUESTION]
    answer = response["answers"][QUESTION]
    choice, probs = answer["choice"], answer["probabilities"]
    assert answer["type"] == "choice" and list(probs) == order and choice in order
    assert all(0 <= p <= 1 for p in probs.values()) and abs(sum(probs.values()) - 1) <= 0.000051 * len(order)
    assert probs[choice] == max(probs.values())
    if split == "dev":
        assert row["request_sha256"] == body_hash
    else:
        assert row["method"] == TAG and row["split"] == split and row["valid_output"] and row["error"] is None
        assert row["public_request_sha256"] == body_hash and row["candidate_order"] == order
        assert row["pred_step_id"] == choice and row["input_tokens"] == public["input_tokens"]
    ids = encode(x)
    assert 0 < len(ids) == public["input_tokens"] == response["usage"]["input_tokens"] == frozen["tokens"] <= 8192
    assert digest(ids) == frozen["hash"], qid
    return dict(qid=qid, split=split, order=order, choice=choice, probabilities=probs,
                tokens=len(ids), input_ids_sha256=frozen["hash"], public_request_sha256=body_hash)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification enabled.")
    audit = dict(script_sha256=sha(Path(__file__).read_bytes()), p3_protocol_hash=P3_DIGEST,
        delivery_manifest_sha256=sha(DELIVERY.read_bytes()), splits={},
        use="Historical native KEV reference for full-menu top-1 only. No inference or scoring.",
        choice="Keep the native service choice. The probability map was rounded to four decimals at source.",
        tokens="P3 stored request hashes and token counts. Reconstructed token IDs from each matched public "
               "request hash to the F/G input_ids SHA-256. No P3 token ID vector was archived.",
        weights="Match adapter and head SHA-256 plus base and initialization revisions in each archived "
                "response against F. Independently hash local head.pt. No adapter or backbone was loaded.",
        differences=["P3 used cuDNN allow_tf32=true. F disabled it in abcd_d_run.py. Both disabled TF32 matmul. "
                     "No bitwise backend parity is claimed.",
                     "P3 used the native single-request service. F encoded the same IDs with isolated branches "
                     "and reused the prefix. G reads frozen representations.",
                     "Dev uses a separate unfinetuned cache with the identical P3 checkpoint identity. "
                     "It retains only the F/G subset. Test and framework_holdout use the formal P3 archive."])
    ck, packed, frozen = frozen_inputs(audit)
    p3, public, original = p3_inputs(audit)
    encode = tokenizer_for(p3, ck, audit)
    output = []
    for split, expected in SIZES.items():
        info = audit["splits"][split] = {}
        rows, kernel_hash = native_rows(split, p3, original, info)
        raw = (HERE / "pro" / split / "inputs.jsonl").read_bytes()
        xs = lines(raw)
        wanted = {k for k, x in packed.items() if x["split"] == split}
        assert len(xs) == len(wanted) == expected
        assert [x["qid"] for x in xs] == [k for k in rows if k in wanted]
        assert split == "dev" or len(rows) == expected
        isolation = Counter()
        matched = []
        for x in xs:
            qid = x["qid"]
            original_x = packed[qid]
            assert dict(x, split=split) == original_x and list(x["menu"]) == list(original_x["menu"])
            row = rows[qid]
            isolation[backend(row["response"], p3, ck, kernel_hash, audit)] += 1
            matched.append(match(original_x, row, public[qid], frozen[qid], encode))
        info.update(matched=len(matched), excluded=len(rows)-len(matched), process_isolation=isolation,
                    public_inputs_sha256=sha(raw), matched_qids_sha256=digest([x["qid"] for x in matched]),
                    max_tokens=max(x["tokens"] for x in matched),
                    rounded_probability_ties=sum(list(x["probabilities"].values()).count(
                        x["probabilities"][x["choice"]]) > 1 for x in matched))
        output.extend(matched)
    assert len(output) == len(packed) and {x["qid"] for x in output} == set(packed)
    payload = b"".join((json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                       for x in output)
    audit.update(rows=len(output), predictions_sha256=sha(payload))
    (HERE / "native_pro.jsonl").write_bytes(payload)
    (HERE / "native_pro_audit.json").write_bytes((json.dumps(audit, indent=2) + "\n").encode())
    print("Verified", SIZES, "sha256", sha(payload))


if __name__ == "__main__":
    main()
