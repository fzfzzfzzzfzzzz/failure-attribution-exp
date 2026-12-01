"""Independent uncached hybrid tree forward for checking the cached benchmark scorer."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys

from kev_mcq_deletion_run import INSTRUCTION, REVISION, WEIGHTS, Scorer, digest, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"
OUT = ROOT / "results/kev_liu_tree_mcq"
# Sample all three datasets. The final question is the earlier animal-sound example.
CASE_IDS = ("NYSEDREGENTS_2014_4_28", "2067720531fc03c017af941cec2f6f40", "7-41")


def unpack(tok, item, labels):
    from kev.api import SystemOneRequest, to_record
    from kev.model import encode

    descriptions = {entry["label"]:entry["text"] for entry in item["choices"]}
    criteria = {k:descriptions[k] for k in labels}
    request = SystemOneRequest(model="kev-4b", state=item["question"], questions={
        "answer":{"type":"choice", "instructions":INSTRUCTION, "criteria":criteria}})
    record, _ = to_record(request)
    enc = encode(tok, record, strict=True, option_isolation=True)
    assert len(enc["opt_idx"]) == 1 and not enc["state_truncated"]
    branches = [[i for i, tag in enumerate(enc["opt"]) if tag == j] for j in range(len(labels))]
    prefix = list(range(branches[0][0]))
    decide = enc["decide_idx"][0]
    assert all(enc["pos"][branch[0]] == len(prefix) for branch in branches)
    assert enc["pos"][decide] == len(prefix) + max(map(len, branches))
    assert [branch[-1] for branch in branches] == enc["opt_idx"][0]
    return enc, prefix, branches, decide


def uncached(tok, model, item, labels):
    import torch

    enc, prefix, branches, decide = unpack(tok, item, labels)
    trunk = model.lm.get_base_model()
    device = next(trunk.parameters()).device
    ids = torch.tensor([enc["ids"]], device=device)
    positions = torch.tensor([enc["pos"]], device=device)
    h = trunk.embed_tokens(ids)
    # Qwen3.5 uses the same positions for the three rotary coordinate channels for text.
    rope = trunk.rotary_emb(h, positions[None].expand(3, -1, -1))
    n = ids.shape[1]
    allowed = torch.zeros(n, n, dtype=torch.bool)
    for t in prefix:
        allowed[t, :t+1] = True
    for branch in branches:
        for t in branch:
            allowed[t, prefix] = True
            allowed[t, branch[0]:t+1] = True
    allowed[decide, :] = True
    mask = torch.zeros_like(allowed, dtype=h.dtype).masked_fill_(~allowed, float("-inf")).to(device)[None,None]
    for layer in trunk.layers:
        if layer.block_type == "full_attention":
            h = layer(h, position_embeddings=rope, attention_mask=mask, position_ids=positions, use_cache=False)
            continue
        if layer.block_type != "linear_attention":
            raise ValueError(f"Unknown mixer {layer.block_type}")
        # No KV or recurrent caches: every linear layer runs its native conv + DeltaNet
        # on every full root-to-leaf row, including the current shared decide state.
        projected = layer.input_layernorm(h)
        mixed = torch.empty_like(h)
        ends = []
        for branch_index, branch in enumerate(branches):
            path = prefix + branch + [decide]
            y = layer.linear_attn(hidden_states=projected[:,path], cache_params=None, attention_mask=None)
            if branch_index == 0:
                mixed[:,prefix] = y[:,:len(prefix)]
            mixed[:,branch] = y[:,len(prefix):-1]
            ends.append(y[:,-1])
        mixed[:,decide] = torch.stack(ends).mean(dim=0)
        h = h + mixed
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = trunk.norm(h).float()
    q = model.head.q(h[0,decide])
    keys = model.head.k(h[0,enc["opt_idx"][0]])
    logits = (keys @ q) * model.head.scale
    return logits.cpu(), q.cpu(), keys.cpu()


def equal_length_replacement(tok,item,label,labels,branches,examples):
    """Change one option's text while fixing all labels, lengths and logical positions."""
    import copy

    variant = copy.deepcopy(item)
    target = next(entry for entry in variant["choices"] if entry["label"]==label)
    original = target["text"]
    for other in examples.values():
        if other["id"]==item["id"] or other["dataset"]!=item["dataset"] or other["answerKey"]==label:
            continue
        for candidate in other["choices"]:
            if candidate["label"]==label and candidate["text"]!=original:
                target["text"] = candidate["text"]
                _, _, other_branches, _ = unpack(tok,variant,labels)
                if other_branches==branches:
                    return variant, other["id"], target["text"]
    raise ValueError(f"No same-length distractor for {item['id']} {label}")


def evaluate(args):
    root = ROOT
    cache = root / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", KEV_DTYPE="fp32",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0,str(root/"vendor/kev"))
    import torch
    from kev.checkpoint import Checkpoint, LoadOptions

    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    weightdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert all(digest(weightdir/n)==v for n,v in WEIGHTS.items())
    def maxdiff(u,v):
        return (u-v).abs().max().item()
    with ExitStack() as stack:
        lock = stack.enter_context((root/f".cache/p2_gpu{args.gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        tok, model = Checkpoint(str(weightdir)).load("cuda",LoadOptions.from_env())
        assert model.hybrid and not model.training and {p.dtype for p in model.parameters()} == {torch.float32}
        if args.optimized:
            from kev_liu_tree import TreeScorer
            optimized = TreeScorer(tok, model)
        native = Scorer(tok, model, stack)
        examples = {x["id"]:x for x in read_jsonl(DATA)}
        output = []
        if args.optimized:
            import kev_liu_tree as tree_module
            optimized_hash = digest(Path(tree_module.__file__))
        else:
            optimized_hash = None
        with torch.inference_mode():
            for uid in CASE_IDS:
                item = examples[uid]
                menu = {v["label"]: v["text"] for v in item["choices"]}
                labels = list(menu)
                _, _, branches, _ = unpack(tok,item,labels)
                longest = labels[max(range(len(branches)),key=lambda i:len(branches[i]))]
                removed = "C" if uid=="7-41" else longest
                reduced_labels = [k for k in labels if k!=removed]
                singleton = [item["answerKey"]]
                menus = [labels,labels[::-1],reduced_labels,singleton]
                evaluated = [uncached(tok,model,item,sub) for sub in menus]
                full, rev, reduced, single = evaluated
                _, native_q, native_k = native.evaluate(item["question"],{k:menu[k] for k in singleton})
                native_z = (native_k@native_q)*model.head.scale
                native_diff = [maxdiff(t, ref.cpu()) for t,ref in zip(single,(native_z,native_q,native_k),strict=True)]
                reverse_diff = [maxdiff(t,ref) for t,ref in zip(full,(rev[0].flip(0),rev[1],rev[2].flip(0)),strict=True)]
                keep = [labels.index(k) for k in reduced_labels]
                delete_diff = [maxdiff(full[0][keep],reduced[0]), maxdiff(full[1],reduced[1]),maxdiff(full[2][keep],reduced[2])]
                rec = dict(id=uid, gold=item["answerKey"], labels=labels, removed=removed, longest=longest,
                           branch_lengths=dict(zip(labels,map(len,branches),strict=True)),
                           max_delta_z_q_k=dict(singleton_vs_stock=native_diff,reverse=reverse_diff,delete=delete_diff),
                           logits={name:dict(zip(opts,z[0].tolist(),strict=True)) for name,opts,z in
                                   zip(("full","reverse","reduced","singleton"),menus,evaluated,strict=True)})
                assert max(native_diff)<0.005, rec
                assert max(reverse_diff)<0.005 and delete_diff[2]<0.005, rec
                assert delete_diff[1]>0.001, rec
                assert removed!=item["answerKey"]
                variant, source, new_text = equal_length_replacement(tok,item,removed,labels,branches,examples)
                substitute = uncached(tok,model,variant,labels)
                substitution_delta = [maxdiff(full[0][keep],substitute[0][keep]), maxdiff(full[1],substitute[1]),
                                      maxdiff(full[2][keep],substitute[2][keep])]
                assert substitution_delta[1]>0.001 and substitution_delta[2]<0.005
                rec["fixed_length_content_substitution"] = dict(label=removed, original=menu[removed], replacement=new_text,
                    donor_id=source, max_delta_common_z_q_k=substitution_delta)
                if args.optimized:
                    prepared = optimized.prepare(item["question"],menu)
                    audit = []
                    def unpack_entry(entry, sub):
                        return (torch.tensor([entry["logits"][k] for k in sub]), torch.tensor(entry["q"]),
                                torch.tensor([entry["k"][k] for k in sub]))
                    grouped = optimized.evaluate(prepared,menus,diagnostics=True)
                    for sub, expected, grouped_entry in zip(menus,evaluated,grouped,strict=True):
                        entry, = optimized.evaluate(prepared,[sub],diagnostics=True)
                        obtained = unpack_entry(entry,sub)
                        dv = [maxdiff(a,b) for a,b in zip(obtained,expected,strict=True)]
                        fresh = optimized.prepare(item["question"],{k:menu[k] for k in sub})
                        fresh_entry, = optimized.evaluate(fresh,[sub],diagnostics=True)
                        fresh_result = unpack_entry(fresh_entry,sub)
                        df = [maxdiff(a,b) for a,b in zip(obtained,fresh_result,strict=True)]
                        dg = [maxdiff(a,b) for a,b in zip(obtained,unpack_entry(grouped_entry,sub),strict=True)]
                        audit.append(dict(uncached=dv, reencoded=df, batched=dg))
                        assert max(dv+df+dg)<0.005, (item["id"],sub, audit, entry["logits"],expected[0].tolist())
                    rec["uncached_vs_optimized"]=audit
                output.append(rec)
        layers = [l.block_type for l in model.lm.get_base_model().layers]
        report = dict(protocol="Independent uncached per-layer full tree-mask / native GatedDeltaNet arithmetic-mean fusion",
                      revision=REVISION, weights=WEIGHTS, reference_sha256=digest(Path(__file__)),
                      optimization_source_sha256=optimized_hash, sample_sha256=digest(DATA), dtype="float32",
                      tf32=False, torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(), full_layers=layers.count("full_attention"),
                      recurrent_layers=layers.count("linear_attention"), cases=output)
        OUT.mkdir(exist_ok=True,parents=True)
        filename="uncached_parity.json" if args.optimized else "uncached_reference.json"
        (OUT/filename).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,default=6)
    parser.add_argument("--optimized",action="store_true")
    evaluate(parser.parse_args())
