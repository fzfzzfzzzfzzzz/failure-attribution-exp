"""Extract frozen single-stem KEV features and audit the actual backbone inputs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

from system_one_d123_features import immutable_json, load, read, sha
from system_one_fact_following_online import publish, save_rows


OUT = Path("results/system_one_value_probe_20261203/online")
PREVIOUS = Path("results/system_one_fact_following_20261203/online/complete.json")
POOLS = ("last16", "last24", "mean16", "mean24", "mean0")


def digest_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def frozen_model(gpu, stack):
    tok, model, identity = load(gpu, stack)
    prior = json.loads(PREVIOUS.read_bytes())
    for key in ("base", "base_revision", "kev_revision", "weights", "dtype", "head_dtype", "torch", "cuda"):
        assert prior["identity"][key] == identity[key], key
    assert prior["identity"]["source_sha256"] == sha(Path("scripts/system_one_d123_features.py"))
    assert {n: sha(Path("vendor/kev/kev") / n) for n in prior["dependencies"]} == prior["dependencies"]
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    return tok, model, identity


def encode_stem(tok, model, text):
    from kev.model import SPECIAL, admit, user_tokens
    encoding = admit(model, tok, {"state": text, "questions": []}, truncate=False)
    boundaries = [tok.convert_tokens_to_ids(s) for s in SPECIAL]
    ids = encoding["ids"]
    assert encoding["state_tokens"] == len(ids) and not encoding["state_truncated"]
    assert ids == [boundaries[0], *user_tokens(tok, text)] and len(ids) > 1
    assert not set(ids[1:]).intersection(boundaries)
    assert not any(encoding[k] for k in ("labels", "decide_idx", "opt_idx"))
    assert encoding["pos"] == list(range(len(ids))) and set(encoding["seg"]) == {0}
    return encoding


class StemReader:
    def __init__(self, model, stack):
        self.model = model
        self.trunk = model.lm.get_base_model()
        self.features = {}
        self.expected = []
        self.observed_ids = []
        self.pointer_calls = 0
        self.stem_length = 0

        def observe(module, args, kwargs):
            ids = kwargs["input_ids"].tolist()
            assert ids == [self.expected]
            assert kwargs["position_ids"].tolist() == [list(range(len(self.expected)))]
            assert kwargs["attention_mask"].tolist() == [[1] * len(self.expected)]
            self.observed_ids.append(ids[0])

        def pointer(module, args, out):
            self.pointer_calls += 1

        stack.callback(model.lm.register_forward_pre_hook(observe, with_kwargs=True).remove)
        stack.callback(model.head.register_forward_hook(pointer).remove)
        for layer, module in ((0, self.trunk.embed_tokens), (16, self.trunk.layers[15]), (24, self.trunk.layers[23])):
            def capture(module, args, out, layer=layer):
                h = out[0] if isinstance(out, tuple) else out
                content = h[0, 1:self.stem_length]
                assert content.shape == (self.stem_length-1, 2560)
                self.features[f"mean{layer}"] = content.float().mean(dim=0)
                if layer:
                    self.features[f"last{layer}"] = content[-1].clone()
            stack.callback(module.register_forward_hook(capture).remove)

    def extract(self, enc, stem_length, full_synthetic=False):
        import torch
        self.features.clear()
        self.observed_ids.clear()
        self.pointer_calls = 0
        self.expected = enc["ids"]
        self.stem_length = stem_length
        if full_synthetic:
            self.model.forward_batch([enc])
            assert self.pointer_calls == 1
        else:
            assert len(enc["ids"]) == stem_length and not enc["decide_idx"] and not enc["opt_idx"]
            self.model._rows_hidden([(enc["ids"], enc["pos"])])
            assert self.pointer_calls == 0
        assert self.observed_ids == [self.expected]
        assert set(self.features) == set(POOLS)
        assert all(x.dtype == (torch.float32 if k.startswith("mean") else torch.bfloat16)
                   for k, x in self.features.items())
        values = {k: self.features[k].detach().cpu().contiguous().clone() for k in POOLS}
        assert all(torch.isfinite(v).all() for v in values.values())
        return values


def sentinel(gpu, out):
    """A non-task fixture probes native full-encoding prefix parity on equal-length suffixes."""
    from system_one_recovery_native import native_question, serialize
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sentinel.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        assert saved["runner_sha256"] == sha(Path(__file__)) and saved["suffix_invariance_at_equal_shape"]
        print("Verified existing prefix sentinel")
        return
    q = dict(evidence="The lantern rested beside the railing. It was then placed on an empty shelf.",
             question_id="fixture", instruction="Read this fixture.")
    with ExitStack() as stack:
        tok, model, ident = frozen_model(gpu, stack)
        reader = StemReader(model, stack)
        stem = encode_stem(tok, model, q["evidence"])
        full = [serialize(tok, model, q, native_question(q, menu)) for menu in ({"a":"green","b":"blue"},
                                                                                {"a":"red","b":"pink"})]
        length = len(stem["ids"])
        assert all(enc["ids"][:length] == stem["ids"] for enc in full)
        assert len(full[0]["ids"]) == len(full[1]["ids"]) and full[0]["ids"] != full[1]["ids"]
        representations = [reader.extract(stem, length)] + [reader.extract(enc, length, full_synthetic=True) for enc in full]
    import torch
    comparisons = {}
    for name, (left, right) in (("stem_only_vs_full", (0, 1)), ("changed_suffix_same_shape", (1, 2))):
        diffs = {}
        for key in POOLS:
            x, y = representations[left][key].float(), representations[right][key].float()
            diffs[key] = dict(bitwise_equal=torch.equal(x,y), max_abs=(x-y).abs().max().item(),
                              rms=(x-y).square().mean().sqrt().item(),
                              relative_l2=((x-y).norm()/x.norm()).item())
        comparisons[name] = diffs
    invariant = all(v["bitwise_equal"] for v in comparisons["changed_suffix_same_shape"].values())
    assert invariant
    immutable_json(path, dict(fixture=q["evidence"], diagnostic_forward_calls=3, actual_model=ident, stem_tokens=length,
                              full_tokens=len(full[0]["ids"]), suffix_invariance_at_equal_shape=invariant,
                              causal_prefix_token_ids_identical=True, differences=comparisons,
                              runner_sha256=sha(Path(__file__))))
    print("Synthetic prefix equivalence:", comparisons)


def extract(public, expected_sha, protocol, protocol_sha, gpu, out):
    if sha(public) != expected_sha or sha(protocol) != protocol_sha:
        raise ValueError("Frozen document digest mismatch")
    rows = read(public)
    assert rows and all(set(r) == {"opaque_id", "evidence"} for r in rows)
    assert len({r["opaque_id"] for r in rows}) == len(rows)
    assert all(isinstance(v, str) and v for r in rows for v in r.values())
    source = sha(Path(__file__))
    fixture = json.loads((out / "sentinel.json").read_bytes())
    assert fixture["runner_sha256"] == source and fixture["suffix_invariance_at_equal_shape"]
    seal = out / "complete.json"
    if seal.exists():
        prior = json.loads(seal.read_bytes())
        assert (prior["public_sha256"],prior["protocol_sha256"],prior["runner_sha256"]) == (expected_sha,protocol_sha,source)
        assert all(sha(out/k) == h for k,h in prior["files"].items())
        print("Verified complete export")
        return
    blocks = out / ".blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    immutable_json(blocks / "input.json",dict(public_sha256=expected_sha,protocol_sha256=protocol_sha,runner_sha256=source))
    started = time.monotonic()
    data, tokens = {}, []
    with ExitStack() as stack:
        import fcntl
        lock = stack.enter_context((blocks / "extract.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tok, model, ident = frozen_model(gpu, stack)
        import torch
        reader = StemReader(model, stack)
        for start in range(0, len(rows), 32):
            chunk = rows[start:start+32]
            path = blocks / f"block_{start:06d}.pt"
            if path.exists():
                batch = torch.load(path, weights_only=True, map_location="cpu")
            else:
                batch = []
                for q in chunk:
                    enc = encode_stem(tok, model, q["evidence"])
                    vector = reader.extract(enc, len(enc["ids"]))
                    ids, = reader.observed_ids
                    meta = dict(opaque_id=q["opaque_id"], input_ids=ids, tokens=len(ids), token_ids_sha256=digest_ids(ids),
                                backbone_calls=1, pointer_calls=reader.pointer_calls)
                    batch.append((meta, vector))
                publish(path, "wb", lambda f: torch.save(batch, f))
            assert [meta["opaque_id"] for meta, vector in batch] == [r["opaque_id"] for r in chunk]
            for meta, vector in batch:
                assert meta["pointer_calls"] == 0 and meta["backbone_calls"] == 1
                data[meta["opaque_id"]] = vector
                tokens.append(meta)
            if len(tokens) % 256 == 0 or len(tokens) == len(rows):
                print("Extracted", len(tokens), "/",len(rows), flush=True)
    assert len(tokens) == len(data) == len(rows)
    save_rows(out / "tokens.jsonl", tokens)
    publish(out / "features.pt", "wb", lambda f: torch.save(data, f))
    immutable_json(seal, dict(endpoints=len(rows), total_input_tokens=sum(m["tokens"] for m in tokens),
                   token_lengths=[min(m["tokens"] for m in tokens), max(m["tokens"] for m in tokens)],
                   max_batch_size=1, padded_tokens=0, backbone_forwards=sum(m["backbone_calls"] for m in tokens),
                   pointer_calls=sum(m["pointer_calls"] for m in tokens),seconds=time.monotonic()-started,
                   public_sha256=expected_sha, protocol_sha256=protocol_sha, runner_sha256=source,
                   files={n:sha(out/n) for n in ("tokens.jsonl","features.pt","sentinel.json")},identity=ident,
                   observed_input="One <state> and escaped public stem only. The native row encoder and direct "
                                  "backbone pre-hook verify IDs, contiguous position IDs and all-one single-row attention.",
                   pooling="Post-block 16/24 last content token BF16; post-block 16/24 and input embedding "
                           "mean over all content tokens FP32. The state delimiter is excluded."))
    print("Completed",len(rows),"singleton stem-only executions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentinel", action="store_true")
    parser.add_argument("--gpu",required=True,type=int)
    parser.add_argument("--out",default=OUT,type=Path)
    parser.add_argument("--public",type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--protocol",type=Path)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    if args.sentinel:
        sentinel(args.gpu, args.out)
    elif all((args.public, args.sha256, args.protocol, args.protocol_sha256)):
        extract(args.public,args.sha256,args.protocol,args.protocol_sha256,args.gpu,args.out)
    else:
        parser.error("Formal extraction requires --public, --sha256, --protocol and --protocol-sha256.")
