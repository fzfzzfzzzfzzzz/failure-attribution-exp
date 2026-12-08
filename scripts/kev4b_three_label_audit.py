"""Verify that native KEV actually sees the five keyed menus requested for each question."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

from kev4b_signal_collect import atomic, digest, lines, record_bytes
from kev_deletion_pilot_infer import REVISION, BASE_REVISION


def encode_all(root, folder):
    cache = root/".cache/huggingface"
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", KEV_DATE_FACTS="0", TOKENIZERS_PARALLELISM="false",
                      CUDA_VISIBLE_DEVICES="")
    sys.path.insert(0,str(root/"vendor/kev"))
    from kev.api import SystemOneRequest, option_text, to_record
    from kev.checkpoint import Checkpoint
    from kev.model import encode, load_tokenizer, SERVE_MAX_STATE, SERVE_MAX_BRANCH
    ck=Checkpoint(str(cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION))
    assert ck.meta.base_revision==BASE_REVISION and not ck.meta.option_isolation
    tok=load_tokenizer(ck.meta.base,revision=BASE_REVISION)
    audit=[]
    for panel,stage in (("old","old_main"),("new","new_base")):
        for r in lines(folder/stage/"inputs.jsonl"):
            ids=[c["id"] for c in r["candidates"]]
            texts=[c["text"] for c in r["candidates"]]
            expected=[]
            for offset in range(5):
                display=ids[offset:]+ids[:offset]
                menu=dict(zip(display,texts,strict=True))
                question=dict(type="choice",instructions=r["instruction"],criteria=menu)
                rec,meta=to_record(SystemOneRequest(model="kev-4b", state=r["evidence"],
                                                    questions={r["question_id"]:question}))
                assert meta[0]["keys"]==display and rec["questions"][0]["options"]==[option_text(k,t) for k,t in menu.items()]
                enc=encode(tok,rec,max_state=SERVE_MAX_STATE,max_branch=SERVE_MAX_BRANCH,strict=True,
                           option_isolation=ck.meta.option_isolation)
                expected.append(dict(display=display,input_ids_sha256=digest(enc["ids"]),tokens=len(enc["ids"])))
            assert len({x["input_ids_sha256"] for x in expected})==5
            audit.append(dict(panel=panel,dataset=r["dataset"],qid=r["qid"],order=ids,views=expected))
    atomic(folder/"expected_label_token_fingerprints.jsonl",b"".join(map(record_bytes,audit)))
    print("Retokenized",len(audit),"questions on CPU",flush=True)


def verify(folder):
    exp=list(lines(folder/"expected_label_token_fingerprints.jsonl"))
    seen={}
    for stage in ("old_main","new_base","new_main"):
        for r in lines(folder/stage/"responses.jsonl"):
            key=(r["dataset"],r["qid"],tuple(r["order"]),tuple(r["display"]))
            assert key not in seen and r["returned_keys"]==r["display"]
            seen[key]=r
    counts=Counter()
    for q in exp:
        order=tuple(q["order"])
        checks=[]
        for v in q["views"]:
            key=(q["dataset"],q["qid"],order,tuple(v["display"]))
            if key not in seen:
                assert q["panel"]=="old" and key[2]==key[3]
                counts["retokenized_cached_originals"]+=1
                continue
            observed=seen[key]
            assert observed["input_ids_sha256"]==v["input_ids_sha256"] and observed["tokens"]==v["tokens"]
            checks.append(observed["input_ids_sha256"])
        assert len(set(checks))==len(checks)==(5 if q["panel"]=="new" else 4)
        counts["matched_"+q["panel"]]+=len(checks)
    assert counts=={"retokenized_cached_originals":232,"matched_old":928,"matched_new":960}
    identity=json.loads((folder/"preflight/label_mapping_check.json").read_bytes())
    probes=list(lines(folder/"preflight/responses.jsonl"))
    original,shifted,repeat=probes
    key=(shifted["dataset"],shifted["qid"],tuple(shifted["order"]),tuple(shifted["display"]))
    official=seen[key]
    assert shifted["input_ids_sha256"]==official["input_ids_sha256"] and shifted["logits"]==official["logits"]
    old=next(q for q in lines(folder.parent/"kev4b_signal_search_20261201/old_bundles.jsonl")
             if (q["dataset"],q["qid"])==(original["dataset"],original["qid"]))
    assert original["order"]==old["full"][0]["order"] and original["logits"]==repeat["logits"]==old["full"][0]["logits"]
    identity["shifted_preflight_vs_formal_max_abs_logit_difference"]=0
    summary=dict(**counts,questions=len(exp),five_distinct_encoded_views_per_question=True,
                 all_observed_returned_keys_aligned=True,tokenizer_base_revision=BASE_REVISION,
                 native_checkpoint_revision=REVISION,independent_repeat=identity)
    atomic(folder/"label_mapping_audit.json",record_bytes(summary))
    print(dict(counts),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("encode","verify"))
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.action=="encode":
        encode_all(args.root.resolve(),args.out)
    else:
        verify(args.out)
