"""Blind single-next-token baseline on the unadapted Qwen3.5-4B-Base model."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from qwen_base_candidate_flip import REPO, REVISION, SNAPSHOT, verify
from system_one_d123_features import immutable_json, sha
from system_one_fact_following_online import public_inputs, save_rows
from system_one_lm_baselines import BASE, DIRECT, render
from system_one_recovery_native import gpu_free


OUT = Path("results/system_one_qwen_value_choice_20261203/online_first")


def run(path, digest, gpu):
    public = public_inputs(path, digest)
    assert len(public) == 384 and all([c["id"] for c in r["candidates"]]==list("ABCDEF") for r in public)
    assert REVISION == BASE == "1001bb4d826a52d1f399e183466143f4da7b741b"
    prior = json.loads(Path("results/system_one_fact_following_20261203/online/complete.json").read_bytes())
    assert prior["identity"]["base_revision"] == REVISION and prior["identity"]["base"] == REPO
    OUT.mkdir(parents=True,exist_ok=True)
    done = OUT/"complete.json"
    if done.exists():
        saved = json.loads(done.read_bytes())
        assert saved["public_sha256"]==digest and saved["runner_sha256"]==sha(Path(__file__))
        assert saved["predictions_sha256"]==sha(OUT/"predictions.jsonl")
        print("Verified completed first-token run")
        return
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    with ExitStack() as stack:
        lock=stack.enter_context(Path(f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hardware=gpu_free(gpu)
        weights=verify()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        tok=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(SNAPSHOT,dtype=torch.bfloat16,attn_implementation="sdpa",
                                                   local_files_only=True).eval().requires_grad_(False).to("cuda")
        assert not any("lora_" in n or "pointer" in n for n,_ in model.named_parameters())
        assert not getattr(model,"peft_config",None) and model.get_output_embeddings() is not None
        calls=[]
        def count(module, args, kwargs):
            calls.append(list(kwargs["input_ids"].shape))
        stack.callback(model.register_forward_pre_hook(count,with_kwargs=True).remove)
        stack.enter_context(torch.inference_mode())
        rows=[]
        started=time.monotonic()
        for j,r in enumerate(public):
            prompt=render(r,cot=False)
            assert prompt.endswith(DIRECT)
            ids=tok.encode(prompt,add_special_tokens=False)
            letters=[c["id"] for c in r["candidates"]]
            continuations=[tok.encode(prompt+" "+c,add_special_tokens=False) for c in letters]
            assert all(v[:-1]==ids for v in continuations)
            letter_ids=[v[-1] for v in continuations]
            assert len(set(letter_ids))==6
            input_ids=torch.tensor([ids],device="cuda")
            calls.clear()
            logits=model(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),logits_to_keep=1,
                         use_cache=False).logits[0,-1].float()
            assert calls==[[1,len(ids)]]
            z=logits[letter_ids].double()
            assert torch.isfinite(z).all()
            conditional=z.log_softmax(dim=0)
            global_log_partition=torch.logsumexp(logits.double(),dim=0)
            best=int(z.argmax())
            best_any=int(logits.argmax())
            rows.append(dict(opaque_id=r["opaque_id"],input_order=j,candidates=r["candidates"],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                input_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
                input_tokens=len(ids),letter_token_ids=letter_ids,logits=z.tolist(),logp=conditional.tolist(),
                probabilities=conditional.exp().tolist(),vocabulary_logprobs=(z-global_log_partition).tolist(),
                probability_mass_on_six=(torch.logsumexp(z,dim=0)-global_log_partition).exp().item(),
                prediction=letters[best],predicted_value=r["candidates"][best]["text"],
                vocab_argmax_id=best_any,vocab_argmax_text=tok.decode([best_any],skip_special_tokens=False),
                vocab_argmax_probability=(logits[best_any].double()-global_log_partition).exp().item(),
                backbone_calls=1))
            if len(rows)%96==0:
                print("Scored",len(rows),"of",len(public),flush=True)
        elapsed=time.monotonic()-started
        model_class=type(model).__name__
        name=torch.cuda.get_device_name()
        params=sum(v.numel() for v in model.parameters())
    save_rows(OUT/"predictions.jsonl",rows)
    immutable_json(done,dict(endpoints=len(rows),backbone_forwards=sum(r["backbone_calls"] for r in rows),
                   repo=REPO,revision=REVISION,source_kev_revision=prior["identity"]["kev_revision"],
                   weights_sha256=weights,runner_sha256=sha(Path(__file__)),
                   renderer_sha256=sha(Path("scripts/system_one_lm_baselines.py")),
                   public_sha256=digest,predictions_sha256=sha(OUT/"predictions.jsonl"),model_class=model_class,
                   parameter_count=params,dtype="bfloat16",attention="sdpa",gpu_name=name,physical_gpu=gpu,
                   acquired_gpu=hardware,elapsed_seconds=elapsed,
                   prompt="system_one_lm_baselines.render(row, cot=False), raw completion; no chat template, no special tokens.",
                   selector="One verified continuation token for each space-prefixed letter in A..F; FP64 "
                            "within-menu log probabilities computed from the original FP32-cast model logits.",
                   packages={k:importlib.metadata.version(k) for k in ("transformers","torch","tokenizers")}))
    print("Completed native bare LM first token run",sha(OUT/"predictions.jsonl"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--gpu",required=True,type=int)
    args=parser.parse_args()
    run(args.public,args.sha256,args.gpu)
