"""Offline replication of Von 1.2 raw Choice logits for the frozen C panel.

Only local installed torch, transformers and tokenizers are imported.
Review references, not executable dependencies:
github.com/wfzyx/von/tree/fd577a87eea6f0a002d256c5c181135d353a3fd0/src/von
  models/option_marker.py, backends/option_marker_backend.py
huggingface.co/wfzyx/von/tree/5df8185a4f2327ad0a7cd117cc4f701ac557b9ae
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import tokenizers
import torch
import torch.nn as nn
import transformers
from transformers.models.modernbert.modeling_modernbert import ModernBertConfig, ModernBertModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C = ROOT / "results/pruning_abcd_20261213/C"
CACHE = ROOT / ".cache/von_20261213"
WEIGHTS = "5df8185a4f2327ad0a7cd117cc4f701ac557b9ae"
FILES = {
    "option_marker.pt": "3faf27f88d30aaf9aa37860d4cdef99f1d05450cf40364f6236ac892d4d139ed",
    "config.json": "091b9a53c47e1cbc0b10b521a2d2f21dedf863851c07122cfa3d3e497e5e82ec",
    "tokenizer.json": "bb637767e8dfb8044597df6c58243bff2e592ae9e3b310c0bbdb8591f6ac543d",
    "marker_calibration.json": "9b32949dcd0cfd122db509c9bd5be67f0cfe35696153aa93d667caf0aae147c9",
}


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(f, data):
    value = (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()
    if f.exists():
        assert f.read_bytes() == value, f
    else:
        f.write_bytes(value)


class Encoder(ModernBertModel):
    # Transformers 4.57 normally derives both masks from a 2D padding mask.
    # Supply the author's explicit full/sliding pair as in Transformers 5.17.
    def _update_attention_mask(self, attention_mask, output_attentions):
        assert not output_attentions and isinstance(attention_mask, tuple)
        return attention_mask


class Von(nn.Module):
    def __init__(self, config):
        super().__init__()
        p = config["rope_parameters"]
        cfg = ModernBertConfig(**config, global_rope_theta=p["full_attention"]["rope_theta"],
                               local_rope_theta=p["sliding_attention"]["rope_theta"], reference_compile=False)
        cfg._attn_implementation = "sdpa"
        self.encoder = Encoder(cfg)
        assert len(self.encoder.layers) == 28 and cfg.hidden_size == 1024
        for layer, kind in zip(self.encoder.layers, config["layer_types"], strict=True):
            assert (layer.attn.local_attention == (-1, -1)) == (kind == "full_attention")
            assert layer.attn.rotary_emb.config.rope_theta == p[kind]["rope_theta"]
        self.scorer = nn.ModuleDict(dict(input_norm=nn.LayerNorm(1024), dense=nn.Linear(1024,512),
                                         norm=nn.LayerNorm(512), out_proj=nn.Linear(512,1)))

    def forward(self, ids, markers, anchor=None):
        # Single unpadded request. All prefix tokens and trailing SEP have
        # segment -1. Every option gets its own group, resetting its RoPE IDs.
        n = len(ids)
        seg, pos = [-1]*n, list(range(n))
        for j, a in enumerate(markers):
            b = markers[j+1] if j+1 < len(markers) else n-1
            pos[a:b] = range(markers[0], markers[0]+b-a)
            seg[a:b] = [j]*(b-a)
        if anchor is not None:
            pos[-1] = anchor
        g = torch.tensor(seg, device="cuda", dtype=torch.int16)
        pid = torch.tensor(pos, device="cuda", dtype=torch.int16)
        allowed = (g[None, :] == -1) | (g[:, None] == g[None, :])
        near = (pid[:,None]-pid[None,:]).abs_() <= self.encoder.config.local_attention // 2
        # Keep row strides 8-aligned on Windows to allow memory-efficient SDPA.
        def additive(mask):
            w = torch.zeros((1,1,n,8*((n+7)//8)), device="cuda", dtype=self.encoder.dtype)[..., :n]
            return w.masked_fill_(~mask, -torch.inf)
        masks = (additive(allowed), additive(near & allowed))
        del allowed, near
        enc = self.encoder(input_ids=torch.tensor([ids],device="cuda"), attention_mask=masks,
                           position_ids=pid.long()[None]).last_hidden_state
        head = self.scorer
        z = head.dense(head.input_norm(enc[0, markers].float()))
        return head.out_proj(head.norm(nn.functional.gelu(z))).flatten().tolist()


def prepare():
    assert sha(C/"inputs.jsonl") == json.loads((C/"protocol.json").read_bytes())["inputs_sha256"]
    cal = json.loads((CACHE/"marker_calibration.json").read_bytes())
    assert cal["independent_options"] and not cal.get("digit_split", False)
    t = tokenizers.Tokenizer.from_file(str(CACHE/"tokenizer.json"))
    t.no_truncation()
    t.no_padding()
    mask, sep = t.token_to_id("[MASK]"), t.token_to_id("[SEP]")
    def clean(s):
        return s.replace("[MASK]", "[\u200dMASK]").replace("[SEP]", "[\u200dSEP]")
    batches = []
    for row in (json.loads(x) for x in (C/"inputs.jsonl").read_bytes().splitlines()):
        assert set(row)=={"state","instruction","options","views","qid","group"}
        state, question = row["state"], row["instruction"]
        prefix = (clean(question)+" "+clean(state)).strip()
        state_tokens = len(t.encode(state, add_special_tokens=False).ids)
        group = []
        for arm, order in row["views"].items():
            opts = " ".join("[MASK] "+clean(row["options"][i].strip()) for i in order)
            suffix = " [SEP] "+opts
            reserve = len(t.encode(clean(question).strip()+suffix).ids)+8
            ids = t.encode(prefix+suffix).ids
            marks = [j for j,x in enumerate(ids) if x==mask]
            assert ids[-1]==sep and len(marks)==len(order)
            # Verify no original bytes lost via any additional tokenizer limit.
            assert state_tokens <= 8192-reserve and len(ids)<=8192
            spans = {k:ids[a:b] for k,a,b in zip(order,marks,marks[1:]+[len(ids)-1],strict=True)}
            if arm=="original":
                base, pref = spans, ids[:marks[0]]
            assert all(v==base[k] for k,v in spans.items()) and pref==ids[:marks[0]]
            item = dict(qid=row["qid"], arm=arm, order=order, input_tokens=len(ids),
                        state_tokens=state_tokens, reserve=reserve, prefix_tokens=marks[0])
            group.append((item,ids,marks))
        assert [x[0]["arm"] for x in group]==["original","reverse","single"]
        assert len(group[0][1]) == len(group[1][1])
        batches.append(group)
    assert len(batches)==134
    return sorted(batches, key=lambda x:-len(x[0][1]))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["raw","anchor"], default="raw")
    p.add_argument("--precision", choices=["fp32","fp16"], default="fp32")
    args = p.parse_args()
    out = HERE / (args.mode+"_"+args.precision)
    out.mkdir(exist_ok=True)
    for name, h in FILES.items():
        assert sha(CACHE/name)==h, name
    batches = prepare()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.39)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_math_sdp(False)
    settings = dict(model="wfzyx/von", revision=WEIGHTS, weights=FILES, mode=args.mode,
                    precision=args.precision, scorer="fp32", sdpa=True, tf32=False,
                    torch=torch.__version__, tokenizers=tokenizers.__version__,
                    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                    input_sha256=sha(C/"inputs.jsonl"), script=sha(Path(__file__)))
    save(out/"setup.json", settings)
    print("Verified inputs and weights", settings["gpu"], flush=True)
    model = Von(json.loads((CACHE/"config.json").read_bytes()))
    w = torch.load(CACHE/"option_marker.pt", weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(w, strict=True, assign=True)
    model.eval().requires_grad_(False)
    if args.precision == "fp16":
        model.encoder.half()
    model.cuda()
    del w
    path = out/"predictions.jsonl"
    prev = [json.loads(x) for x in path.read_bytes().splitlines()] if path.exists() else []
    done = {(x["qid"],x["arm"]) for x in prev}
    assert len(prev)==len(done)
    start = time.monotonic()
    with path.open("ab") as dest:
        for group in batches:
            # For this mechanism control reuse the full menu's final SEP position.
            # The two original-length requests are unchanged by construction.
            anchor = len(group[0][1])-1 if args.mode=="anchor" else None
            for item, ids, marks in (group if anchor is None else group[-1:]):
                key = item["qid"],item["arm"]
                if key in done:
                    continue
                t0 = time.monotonic()
                z = model(ids,marks,anchor)
                dt = time.monotonic()-t0
                pred = item["order"][z.index(max(z))]
                result = dict(**item,logits=z,choice=pred,elapsed=dt,sep_pos=len(ids)-1 if anchor is None else anchor)
                dest.write((json.dumps(result,allow_nan=False)+"\n").encode())
                dest.flush()
                done.add(key)
                if len(done)<=3 or len(done)%15==0:
                    print(len(done),len(ids),round(dt,3),round(time.monotonic()-start,2),
                          "peak MB", round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    assert len(done) == (402 if args.mode=="raw" else 134)
    save(out/"complete.json", dict(rows=len(done), setup_sha256=sha(out/"setup.json"),
                                    predictions_sha256=sha(path)))


if __name__ == "__main__":
    main()
