"""Read KEV's native decision hidden state using its pointer and the base's tied vocabulary weights."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from system_one_recovery_native import ROOT, RUN, Reader, digest, dump, gpu_free


def run(gpu):
    cache = ROOT / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
    sys.path[:0] = [str(ROOT/"vendor/kev"),str(ROOT/"scripts")]
    import torch
    import torch.nn.functional as F
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev_mcq_deletion_run import REVISION, WEIGHTS
    ckdir = cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION
    assert {k:digest(ckdir/k) for k in WEIGHTS} == WEIGHTS
    ck = Checkpoint(str(ckdir))
    snap = cache/"hub/models--Qwen--Qwen3.5-4B-Base/snapshots"/ck.meta.base_revision
    config = json.loads((snap/"config.json").read_text())
    index = json.loads((snap/"model.safetensors.index.json").read_text())
    assert config["tie_word_embeddings"] and config["text_config"]["tie_word_embeddings"]
    assert not any(k.endswith("lm_head.weight") for k in index["weight_map"])
    assert not ck.meta.special_embeddings
    dest = RUN/"matched_head"
    dest.mkdir(parents=True, exist_ok=True)
    panel = [json.loads(l) for l in (RUN/"panel.jsonl").read_text().splitlines()]
    assert all(not (set(q) & {"answerKey","gold","rationale","answer"}) for q in panel)
    legacy = {}
    for line in (RUN/"native/predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["method"] == "E0":
            legacy[r["dataset"],r["qid"]] = r["logits"]
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows, excluded = 0,[]
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT/f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = gpu_free(gpu)
        tok, model = ck.load("cuda", LoadOptions(dtype=torch.bfloat16, merge=False,
                              attn="sdpa", temperature=1., backend="torch", cuda_graphs=False, fused=False))
        reader = Reader(tok,model,stack)
        stack.enter_context(torch.inference_mode())
        weight = model.lm.get_base_model().embed_tokens.weight
        assert weight.shape[0] == config["text_config"]["vocab_size"]
        hs = []
        def capture(m, args):
            hs.append(args[0].detach())
        stack.callback(model.head.register_forward_pre_hook(capture).remove)
        test = panel[0]
        reader.measured(test, {c["id"]:c["text"] for c in test["candidates"]}, "E0")
        output=dest/"predictions.jsonl"
        with output.open("x",encoding="utf8") as f:
            for q in panel:
                menu = {c["id"]:c["text"] for c in q["candidates"]}
                groups = {t:[tok.encode(p+label, add_special_tokens=False) for label in menu]
                          for t,p in (("space"," "),("bare",""))}
                if any(len(ids)!=1 for ids in groups["space"]+groups["bare"]):
                    excluded.append(dict(dataset=q["dataset"],qid=q["qid"],tokenizations=groups))
                    continue
                hs.clear()
                orig = reader.measured(q,menu,"E0")
                assert orig["logits"] == legacy[q["dataset"],q["qid"]] and len(hs) == 1
                h, = hs
                assert h.ndim == 1 and h.shape == weight.shape[1:]
                torch.cuda.synchronize()
                start=time.perf_counter()
                # The untuned embedding is the original tied LM output weight matrix.
                vocab=F.linear(h.to(weight.dtype), weight).float()
                logZ=torch.logsumexp(vocab,0)
                max_id=int(vocab.argmax())
                reads={}
                for tag, columns in groups.items():
                    ids=[a[0] for a in columns]
                    assert len(set(ids)) == len(menu)
                    z=vocab[ids]
                    reads[tag]=dict(token_ids=dict(zip(menu,ids,strict=True)),
                                    logits=dict(zip(menu,z.tolist(),strict=True)),
                                    normalized_probabilities=dict(zip(menu,z.softmax(0).tolist(),strict=True)),
                                    total_vocab_probability=(z-logZ).exp().sum().item(),
                                    prediction=list(menu)[z.argmax().item()])
                torch.cuda.synchronize()
                extra=time.perf_counter()-start
                f.write(dump(dict(dataset=q["dataset"],qid=q["qid"],split=q["split"],native=orig,
                              readouts=reads, max_vocab_id=max_id, max_vocab_token=tok.decode([max_id]),
                              lm_head_seconds=extra, decision_position=orig["decide_idx"][0]))+"\n")
                rows+=1
        with (dest/"metadata.json").open("x",encoding="utf8") as f:
            f.write(dump(dict(rows=rows,excluded=excluded,device=device,primary="space",
                sensitivity="bare",dtype="bf16 native tied projection then fp32 softmax",
                pointer_original_exact_replay=True,panel_sha256=digest(RUN/"panel.jsonl"),
                base_manifest_sha256=digest(snap/"model.safetensors.index.json"),base_revision=ck.meta.base_revision,
                revision=REVISION,head_weights=WEIGHTS,source_sha256=digest(Path(__file__)),
                predictions_sha256=digest(output),argv=sys.argv))+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=int,required=True)
    run(cli.parse_args().gpu)
