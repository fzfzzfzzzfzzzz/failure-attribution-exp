"""Run Laya's released typed-choice path and preflight its native 512-token budget."""
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import string
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REVISION = "44240c3b14f06c5559c20adeb61eb6aa89fa2007"
DATA = ROOT / "data/processed/system_one_math_20261203"


def runtime():
    try:
        import laya
    except ModuleNotFoundError as e:
        if e.name != "laya":
            raise
        sys.path.insert(0, str(ROOT/".cache/laya_field_swap_20261202/runtime"))
        import laya
    if version("laya") != "0.3.21":
        raise ValueError("Laya evaluation is pinned to laya==0.3.21")
    return laya


def question(instruction, choices):
    return {"type":"choice", "instructions":instruction,
            "criteria":dict(zip(string.ascii_uppercase[:len(choices)],choices,strict=True))}


def full_input(tokenizer, state, instruction, opts):
    from laya.common import build_sequence, encode_text, render_options
    definition = question(instruction, opts)
    internal = dict(t="choice",ins=instruction,crit=definition["criteria"])
    ids, markers = build_sequence(tokenizer, state, internal, max_len=512, head_max_len=192)
    encode = lambda s: encode_text(tokenizer,s,add_special_tokens=False)["input_ids"]
    prefix = [tokenizer.cls_token_id, *encode("choice question: "+instruction), tokenizer.sep_token_id]
    expected=list(prefix)
    for text in render_options(internal):
        expected.extend([tokenizer.mask_token_id,*encode(" "+text)])
    expected.extend([tokenizer.sep_token_id,*encode(state),tokenizer.sep_token_id])
    return ids, len(expected), ids==expected and len(markers)==len(opts)


class Laya:
    def __init__(self, path, device):
        lib=runtime()
        self.agent=lib.load(str(path), device=device)
        self.captured=[]
        decode=self.agent._decode_answers
        def observe(logits, act, items, ids, internal, offset, lang=None):
            k=len(items[0]["markers"])
            self.captured.append((logits[offset,:k].copy(),items[0]["ids"]))
            return decode(logits, act, items, ids, internal, offset, lang)
        self.agent._decode_answers=observe

    def predict(self, state, instruction, choices, **unused):
        from laya.common import temp_bucket, QTYPES
        schema=question(instruction, choices)
        raw=self.agent.predict(state,{"answer":schema})["answers"]["answer"]
        (logits,encoded),=self.captured
        self.captured.clear()
        keys=list(schema["criteria"])
        qt=QTYPES["choice"]
        t=self.agent.temperature_by_options.get(temp_bucket(qt,len(keys)),self.agent.temperature[qt])
        z=logits.astype(float)/t
        p=np.exp(z-z.max());p/=p.sum()
        if (keys[int(np.argmax(p))]!=raw["choice"] or list(raw["probabilities"])!=keys
            or not np.allclose(p,list(raw["probabilities"].values()),rtol=0,atol=0.000051)):
            raise ValueError("Laya native answer/probability verification failed")
        return dict(choice_index=keys.index(raw["choice"]),probabilities=p.tolist(),
                    option_logits=logits.tolist(),temperature=t,output_tokens=0,input_tokens=len(encoded),
                    ids_sha256=hashlib.sha256(json.dumps(encoded).encode()).hexdigest())


def load_laya_model(path, device):
    if Path(path).name != REVISION:
        raise ValueError("Unexpected Laya revision")
    return Laya(path, device)


def prepare(weights):
    from transformers import AutoTokenizer
    from system_one_math_run import INSTRUCTION
    from system_one_math_data import freeze, read_rows, checksum
    runtime()
    tok=AutoTokenizer.from_pretrained(str(weights/"tokenizer"),local_files_only=True)
    eligible={}
    manifest={}
    for name in ("smoke","compact","core"):
        rows=read_rows(DATA/(name+".jsonl"))
        accepted=[];rejected=[]
        for r in rows:
            seq, requested, full = full_input(tok, r["question"], INSTRUCTION, r["choices"])
            if full:
                accepted.append(r)
            else:
                rejected.append(dict(item_id=r["item_id"],benchmark=r["benchmark"],
                                     native_tokens=len(seq),required_tokens=requested))
        eligible[name]=accepted
        manifest[name]=dict(rows=len(rows),eligible=len(accepted),source_sha256=checksum(DATA/(name+".jsonl")),
                            excluded_by_benchmark=Counter(r["benchmark"] for r in rejected),rejected=rejected)
    prefix={r["item_id"] for r in eligible["compact"]}
    core={r["item_id"] for r in eligible["core"]}
    assert len(eligible["smoke"])==4 and prefix<=core
    arranged=eligible["compact"]+[r for r in eligible["core"] if r["item_id"] not in prefix]
    freeze(DATA/"laya_core_eligible.jsonl",arranged)
    manifest.update(native_max_len=512,native_head_max_len=192,
                    input_sha256=checksum(DATA/"laya_core_eligible.jsonl"),compact_prefix_count=len(prefix))
    freeze(DATA/"laya_eligibility.json",manifest)
    print({k:len(v) for k,v in eligible.items()})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    prepare(parser.parse_args().weights)
