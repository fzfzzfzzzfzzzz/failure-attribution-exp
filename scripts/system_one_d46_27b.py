"""Evaluate the released Kev-27B v1 LoRA on unquantized, layer-sharded 3090s."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess

from system_one_d46_run import collect, sha


KEV = "jaredpalmer/kev-27b"
REVISION = "01b81998019be550f0ae858727df49bac9511195"
BASE = "Qwen/Qwen3.8-27B"
BASE_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"


def verify(root, manifest, repo, revision, names):
    release = json.loads(manifest.read_bytes())
    if release["sha"] != revision or release["id"] != repo:
        raise ValueError("Incorrect release manifest " + repo)
    entries = {entry["rfilename"]: entry for entry in release["siblings"]}
    digests = {}
    for name in names:
        entry, path = entries[name], root / name
        if path.stat().st_size != entry["size"]:
            raise ValueError("Invalid size " + name)
        if "lfs" in entry:
            digest = sha(path)
            expected = entry["lfs"]["sha256"]
        else:
            prefix = ("blob " + str(entry["size"]) + "\0").encode()
            digest = hashlib.sha1(prefix + path.read_bytes()).hexdigest()
            expected = entry["blobId"]
        if digest != expected:
            raise ValueError("Invalid release digest " + name)
        digests[name] = digest
    return digests


def acquire_gpus(physical, stack):
    for index in physical:
        lock = stack.enter_context((Path.home() / (".d46_gpu_" + index + ".lock")).open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pids = subprocess.check_output(["nvidia-smi", "-i", index, "--query-compute-apps=pid",
                                        "--format=csv,noheader"], text=True).strip()
        if pids:
            raise RuntimeError("Physical GPU " + index + " already has compute processes")


def score_anchor(model, tokenizer):
    from system_one_recovery_native import native_question, serialize
    row = dict(evidence="Work modulo 10.\nRegister A starts at 2.\nSet B to A plus 3.\nSet C to B plus 4.",
               question_id="value", instruction="Choose the final value in register C.")
    menu = {"a": "2", "b": "5", "c": "9", "d": "6", "e": "1"}
    enc = serialize(tokenizer, model, row, native_question(row, menu))
    return model.forward_batch([enc])[0][0].float().cpu()


def sharded_placement(model, tokenizer, devices):
    import torch
    from accelerate import dispatch_model

    trunk = model.lm.get_base_model()
    entry = torch.device("cuda:0")
    model.device = str(entry)
    model.head.to(entry)
    other = {name: mod for name, mod in trunk.named_children() if name != "layers"}
    for mod in other.values():
        mod.to(entry)

    # Run all arithmetic of one fixed public anchor on GPU 0. Move each full layer
    # to that same GPU around its normal forward so the 51 GB trunk fits there.
    def push(layer, args):
        layer.to(entry)

    def pull(layer, args, output):
        layer.to("cpu")

    with torch.inference_mode(), ExitStack() as hooks:
        for layer in trunk.layers:
            hooks.callback(layer.register_forward_pre_hook(push).remove)
            hooks.callback(layer.register_forward_hook(pull).remove)
        reference = score_anchor(model, tokenizer)
    for mod in other.values():
        mod.to("cpu")
    torch.cuda.empty_cache()

    layer_count = len(trunk.layers)
    if layer_count != 64 or not model.hybrid:
        raise ValueError("Unexpected 27B architecture")
    placement = {name: 0 for name in other}
    placement.update({"layers." + str(i): min(devices-1, i*devices//layer_count)
                      for i in range(layer_count)})
    dispatch_model(trunk, device_map=placement, main_device=0, skip_keys=["past_key_values"])
    with torch.inference_mode():
        distributed = score_anchor(model, tokenizer)
    torch.testing.assert_close(distributed, reference, rtol=1e-5, atol=1e-5)
    return placement, dict(reference_single_gpu=reference.tolist(), layer_sharded=distributed.tolist(),
                           max_absolute_error=(reference-distributed).abs().max().item())


def main(args):
    physical = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(physical) < 3 or len(set(physical)) != len(physical) or not all(i.isdigit() for i in physical):
        raise ValueError("Select at least three distinct physical GPUs")
    cache = args.hub.absolute()
    os.environ.update(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    weights = args.base.absolute()
    shard_names = sorted(set(json.loads((weights / "model.safetensors.index.json").read_bytes())["weight_map"].values()))
    if len(shard_names) != 18:
        raise ValueError("Expected the 18 official Qwen base shards")
    names = shard_names + ["config.json", "model.safetensors.index.json", "tokenizer_config.json",
                           "tokenizer.json", "merges.txt", "vocab.json", "chat_template.jinja"]
    base_digests = verify(weights, args.base_manifest, BASE, BASE_REVISION, names)
    adapter = args.adapter.absolute()
    adapter_digests = verify(adapter, adapter / "release.json", KEV, REVISION,
                             ["head.pt", "adapter_config.json", "adapter_model.safetensors"])
    snapshot = cache / "models--Qwen--Qwen3.8-27B" / "snapshots" / BASE_REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in names:
        path, target = snapshot / name, weights / name
        if not path.exists():
            path.symlink_to(target)
        if path.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError("Wrong cached base link for " + name)
    with ExitStack() as stack:
        acquire_gpus(physical, stack)
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ck = Checkpoint(str(adapter))
        if ck.full or (ck.meta.base, ck.meta.base_revision) != (BASE, BASE_REVISION):
            raise ValueError("Unexpected head.pt base or checkpoint layout")
        tok, model = ck.load("cpu", LoadOptions(dtype=torch.bfloat16, merge=False, attn="sdpa",
                             temperature=1., backend="torch", cuda_graphs=False, fused=False))
        model.eval().requires_grad_(False)
        if model.dtype != "bfloat16" or not hasattr(model.lm, "peft_config"):
            raise ValueError("Native unmerged bf16 LoRA required")
        placement, parity = sharded_placement(model, tok, len(physical))

        def sync():
            for i in range(len(physical)):
                torch.cuda.synchronize(i)

        gpu_info = [subprocess.check_output(["nvidia-smi", "-i", i, "--query-gpu=name,uuid,driver_version",
                    "--format=csv,noheader"], text=True).strip() for i in physical]
        identity = dict(model=KEV, tag="v1-lora", revision=REVISION, base=BASE, base_revision=BASE_REVISION,
                        adapter_release_digests=adapter_digests, base_release_digests=base_digests,
                        host=socket.gethostname(), gpus=gpu_info, original_gpu_indices=physical,
                        dtype=model.dtype, head_dtype=str(model.head.q.weight.dtype), temperature=model.head.temperature,
                        merged=False, attention="sdpa", backend="torch", cuda_graphs=False, fused=False,
                        layer_placement=placement, single_gpu_parity=parity, loader_sha256=sha(__file__),
                        packages={key:version(key) for key in ("torch","transformers","peft","accelerate")})
        collect(args, tok, model, identity, sync=sync)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "out", "adapter", "base", "base-manifest", "hub"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.set_defaults(size="27B")
    main(parser.parse_args())
