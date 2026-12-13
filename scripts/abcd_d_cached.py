"""Contingency CPU/FP32 route for D. Cache the shared prefix, never the final answer.

Every native menu runs a fresh causal continuation. Every tree menu recomputes
the shared decision with its actual branch subset. Assert token-level equivalence
of tree subbranches before reuse. Validate both against uncached inference.
"""
from collections import defaultdict
from contextlib import ExitStack
import copy
import hashlib
import json
import math
import time
from pathlib import Path

from abcd_d_run import parse, load_model, encode_view, measure, digest, read_jsonl, write_json


def split(iso, order):
    prefix = iso["opt"].index(0)
    spans = []
    first = prefix
    for i, end in enumerate(iso["opt_idx"][0]):
        span = range(first, end+1)
        assert iso["opt"][first:end+1] == [i]*len(span)
        assert iso["pos"][first:end+1] == list(range(prefix, prefix+len(span)))
        spans.append(span)
        first = end+1
    assert iso["decide_idx"] == [first] and iso["pos"][first] == prefix+max(map(len,spans))
    assert first+1 == len(iso["ids"]) and len(order) == len(spans)
    return prefix, spans, {i:iso["ids"][s.start:s.stop] for i,s in zip(order,spans,strict=True)}


def branch_cache(tree, initial, iso, order, length, spans):
    import torch
    from kev_liu_tree import Prepared
    # No padding of recurrent states. Run equal-length option spans together.
    groups = defaultdict(list)
    for j, span in enumerate(spans):
        groups[len(span)].append(j)
    states = [None]*len(order)
    banks = [([None]*len(order), [None]*len(order)) for _ in tree.trunk.layers]
    for group in groups.values():
        cache = copy.deepcopy(initial)
        cache.reorder_cache(torch.zeros(len(group), dtype=torch.long))
        tokens = torch.tensor([iso["ids"][spans[j].start:spans[j].stop] for j in group])
        out = tree.model.lm(input_ids=tokens, past_key_values=cache, use_cache=True)
        for p,j in enumerate(group):
            states[j] = out.last_hidden_state[p,-1].float().clone()
        for l, layer in enumerate(tree.trunk.layers):
            if layer.block_type == "full_attention":
                a, b = cache.layers[l].keys[:,:,length:], cache.layers[l].values[:,:,length:]
            else:
                assert layer.block_type == "linear_attention"
                a, b = cache.get_conv_state(l, state_idx=0), cache.get_recurrent_state(l, state_idx=0)
            for p,j in enumerate(group):
                banks[l][0][j], banks[l][1][j] = a[p:p+1].clone(), b[p:p+1].clone()
        del out, cache, a, b
    merged = []
    for l, (a,b) in enumerate(banks):
        if tree.trunk.layers[l].block_type == "full_attention":
            merged.append((torch.cat([initial.layers[l].keys, *a], 2), torch.cat([initial.layers[l].values, *b], 2)))
        else:
            merged.append((torch.cat(a, 0),torch.cat(b, 0)))
    return Prepared(tuple(order), length, spans, iso["ids"][-1], torch.stack(states), merged)


def cached(row, tok, model, tree):
    import torch
    tic = time.perf_counter
    start = tic()
    orders = dict(full=list(row["menu"]), **row["short"])
    encodings = {a:encode_view(row, order, tok, model) for a, order in orders.items()}
    iso = encodings["full"][1]
    P, spans, options = split(iso, orders["full"])
    for a,(native, short) in encodings.items():
        length,_, sub = split(short, orders[a])
        assert P == length and native["ids"][:P] == iso["ids"][:P] and short["ids"][-1] == iso["ids"][-1]
        assert all(options[i] == sub[i] for i in orders[a])
    t = tic()
    initial = model.lm(input_ids=torch.tensor([iso["ids"][:P]]), use_cache=True).past_key_values
    assert initial.get_seq_length() == P
    prefix_time = tic()-t
    t = tic()
    prepared = branch_cache(tree, initial, iso, orders["full"], P, spans)
    prep_time = tic()-t
    views = {}
    for a,order in orders.items():
        enc,_ = encodings[a]
        raw = json.dumps(enc["ids"], separators=(",",":")).encode()
        info = dict(order=order, tokens=len(enc["ids"]), input_ids_sha256=hashlib.sha256(raw).hexdigest(),
                    state_tokens=enc["state_tokens"])
        t = tic()
        h, = model._rows_hidden([(enc["ids"][P:], enc["pos"][P:])], cache=initial, prefix_len=P)
        z = model.head(h[enc["decide_idx"][0]-P], h[torch.tensor(enc["opt_idx"][0])-P]).float().tolist()
        info["native"] = dict(logits=z, choice=order[z.index(max(z))], seconds=tic()-t)
        t = tic()
        answer, = tree.evaluate(prepared,[order])
        assert answer["n_tokens"] == len(enc["ids"]) and list(answer["logits"]) == order
        z = list(answer["logits"].values())
        info["tree"] = dict(logits=z, choice=order[z.index(max(z))], seconds=tic()-t)
        assert initial.get_seq_length() == P
        views[a] = info
    return dict(qid=row["qid"], views=views, prefix_seconds=prefix_time, tree_setup_seconds=prep_time, elapsed=tic()-start)


def main(args):
    import fcntl
    assert args.cpu
    path = args.directory
    inp = path/"inputs.jsonl"
    assert digest(inp) == json.loads((path/"freeze.json").read_bytes())["inputs_sha256"]
    all_rows = sorted(read_jsonl(inp),key=lambda r:len(r["state"]))
    rows = all_rows[args.index::args.shards]
    print("loading",len(rows),flush=True)
    target = path/f"cpu{args.index:02}.jsonl"
    manifest = target.with_suffix(".json")
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tok,model,tree,meta = load_model(args)
        import torch
        meta["scripts"][Path(__file__).name] = digest(Path(__file__))
        meta.update(inputs=digest(inp), n=len(rows), index=args.index, shards=args.shards, threads=args.threads)
        with torch.inference_mode():
            if manifest.exists():
                header = json.loads(manifest.read_bytes())
                assert header["identity"] == meta
            else:
                assert not target.exists()
                print("validating cache", flush=True)
                sample = all_rows[0]
                validation = cached(sample,tok,model,tree)
                order = sample["short"]["masprism_top3"]
                assert len(order)>1
                direct = measure(sample,order,tok,model,tree,lambda:None,False)
                check = validation["views"]["masprism_top3"]
                assert direct["input_ids_sha256"] == check["input_ids_sha256"]
                for key in ("native","tree"):
                    assert direct[key]["choice"] == check[key]["choice"]
                    assert max(abs(a-b) for a,b in zip(direct[key]["logits"],check[key]["logits"],strict=True)) < .001
                print("validation ok", direct, check, flush=True)
                header = dict(identity=meta, validation=dict(qid=sample["qid"],direct=direct,cached=check))
                write_json(manifest,header)
            if args.smoke:
                return
            old = read_jsonl(target) if target.exists() else []
            assert [r["qid"] for r in old] == [r["qid"] for r in rows[:len(old)]]
            with target.open("a",encoding="utf8",newline="\n") as stream:
                for j,row in enumerate(rows[len(old):],len(old)):
                    result = cached(row,tok,model,tree)
                    stream.write(json.dumps(result,allow_nan=False)+"\n")
                    stream.flush()
                    print(j+1,len(rows),row["qid"],round(result["elapsed"],3),flush=True)
            write_json(manifest,dict(header,sha256=digest(target),rows=len(rows)))


if __name__ == "__main__":
    main(parse())
