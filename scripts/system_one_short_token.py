"""Generate exactly 1/2 greedy vocabulary IDs instead of 1/2 continuous feedback vectors."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from choice_response_models import open_model, sha
from system_one_structure import encode_item, read_items, readout, save


def run(args):
    import torch
    from safetensors import safe_open

    items = read_items(args.inputs)
    args.out.mkdir(exist_ok=False, parents=True)
    with open_model("tree", gpu=args.gpu, root=args.root) as runner, torch.inference_mode():
        tok, model = runner.tok, runner.tree.model
        trunk = model.lm.get_base_model()
        snapshot = args.root/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/runner.metadata["base_revision"]
        config = json.loads((snapshot/"config.json").read_text())
        vocab = int(config["text_config"]["vocab_size"])
        key = "model.language_model.embed_tokens.weight"
        windex = json.loads((snapshot/"model.safetensors.index.json").read_text())["weight_map"]
        assert config["tie_word_embeddings"] and not any("lm_head" in k for k in windex)
        table = trunk.embed_tokens.weight[:vocab]
        with safe_open(snapshot/windex[key], framework="pt", device="cpu") as src:
            ref = src.get_slice(key)
            # The adapter only patches projections. Check exact rows at both ends and center.
            assert tuple(ref.get_shape()) == tuple(table.shape)
            for i in (0,1,vocab//2,vocab-1):
                assert torch.equal(table[i:i+1].cpu(),ref[i:i+1].to(table.dtype))
        save(args.out/"manifest.json", dict(command=sys.argv, sha256_script=sha(__file__),
             inputs_sha256=sha(args.inputs), weights=runner.metadata, vocab_size=vocab, tied_weight=key,
             selection="greedy over all original vocabulary logits, fixed length even after EOS, no gold; no final answer generated, native pointer reads original decision marker",
             rounds=[1,2], serial_steps=[3,4], cache=True))
        def predict(enc, count):
            ids = torch.tensor([enc["ids"]], device=table.device)
            out = trunk(input_ids=ids[:,:-1], use_cache=True)
            opts = out.last_hidden_state[0,enc["opt_idx"][0]].float().clone()
            extra = []
            for _ in range(count):
                v = torch.nn.functional.linear(out.last_hidden_state[:, -1], table)
                token = v.argmax(-1,keepdim=True)
                extra.append(int(token.item()))
                out = trunk(input_ids=token, use_cache=True, past_key_values=out.past_key_values)
            final = trunk(input_ids=ids[:,-1:],use_cache=True,past_key_values=out.past_key_values)
            assert final.past_key_values.get_seq_length() == ids.shape[1]+count
            z,_ = readout(model, final.last_hidden_state[0,-1],opts)
            return z, extra
        predict(encode_item(tok,model,items[0])[0],2)
        with (args.out/"predictions.jsonl").open("x",encoding="utf-8") as output:
            for item in items:
                observed = None
                for count in (1,2):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    enc, labels = encode_item(tok,model,item)
                    z, extra = predict(enc,count)
                    if observed is not None:
                        assert extra[:1] == observed
                    observed = extra
                    l, p = z.tolist(), z.softmax(-1).tolist()
                    decoded = tok.decode(extra,skip_special_tokens=False)
                    torch.cuda.synchronize()
                    row = dict(dataset=item["dataset"],qid=item["qid"],method="B2_greedy"+str(count),
                               prediction=labels[l.index(max(l))],labels=labels,logits=dict(zip(labels,l)),
                               probs=dict(zip(labels,p)),input_tokens=len(enc["ids"]),processed_tokens=len(enc["ids"])+count,
                               output_tokens=count,added_positions=count,generated_ids=extra,generated_text=decoded,
                               forwards=count+2,serial_steps=count+2,seconds=time.perf_counter()-start,
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                    output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                output.flush()
        save(args.out/"complete.json",dict(rows=2*len(items),sha256=sha(args.out/"predictions.jsonl")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    run(args)
