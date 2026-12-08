"""Re-create each physical request on CPU and check its recorded native encoding and scores."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from kev4b_signal_collect import atomic, digest, lines, record_bytes
from kev_deletion_pilot_infer import BASE_REVISION, REVISION


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_stage(root, folder, stage):
    cache = root / ".cache/huggingface"
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache/"hub"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", KEV_DATE_FACTS="0", CUDA_VISIBLE_DEVICES="",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    sys.path.insert(0,str(root/"vendor/kev"))
    from kev.api import SystemOneRequest, option_text, to_record
    from kev.checkpoint import Checkpoint
    from kev.model import encode, load_tokenizer, SERVE_MAX_BRANCH, SERVE_MAX_STATE
    ck = Checkpoint(str(cache/"hub/models--jaredpalmer--kev-4b/snapshots"/REVISION))
    assert ck.meta.base_revision==BASE_REVISION and not ck.meta.option_isolation
    tokenizer = load_tokenizer(ck.meta.base, revision=BASE_REVISION)
    base=folder/stage
    inputs={(r["dataset"],r["qid"]):r for r in lines(base/"inputs.jsonl")}
    results=[]
    for plan in lines(base/"probe_manifest.jsonl"):
        key=(plan["dataset"],plan["qid"])
        row=inputs[key]
        texts={c["id"]:c["text"] for c in row["candidates"]}
        for p in plan["probes"]:
            menu=dict(zip(p["display"],(texts[c] for c in p["order"]),strict=True))
            q=dict(type="choice",instructions=row["instruction"],criteria=menu)
            rec,meta=to_record(SystemOneRequest(model="kev-4b",state=row["evidence"],
                                                questions={row["question_id"]:q}))
            assert meta[0]["keys"]==p["display"]
            assert rec["questions"][0]["options"]==[option_text(k,v) for k,v in menu.items()]
            enc=encode(tokenizer,rec,max_state=SERVE_MAX_STATE,max_branch=SERVE_MAX_BRANCH,
                       strict=True,option_isolation=ck.meta.option_isolation)
            results.append(dict(dataset=key[0],qid=key[1],probe_id=p["probe_id"],tokens=len(enc["ids"]),
                                input_ids_sha256=digest(enc["ids"])))
    atomic(base/"expected_encodings.jsonl",b"".join(record_bytes(r) for r in results))
    print(stage,len(results),"encodings",flush=True)


def verify(folder):
    previous=json.loads((folder.parent/"kev4b_three_20261201/old_main/model.json").read_bytes())
    report=dict(model=previous,stages={},normalization="Native probabilities checked against softmax of FP32 pointer logits in the adapter on every measured menu.")
    for part in ("old","new"):
        base=folder/part
        identity=json.loads((base/"identity.json").read_bytes())
        complete=json.loads((base/"complete.json").read_bytes())
        assert previous==json.loads((base/"model.json").read_bytes())
        assert file_sha(base/"responses.jsonl")==complete["responses_sha256"]
        assert digest(identity)==complete["run_id"]
        assert file_sha(base/"inputs.jsonl")==identity["inputs_sha256"]
        assert file_sha(base/"probe_manifest.jsonl")==identity["manifest_sha256"]
        expected={(r["dataset"],r["qid"],r["probe_id"]):r for r in lines(base/"expected_encodings.jsonl")}
        rows=list(lines(base/"responses.jsonl"))
        probes={(m["dataset"],m["qid"],p["probe_id"]):p for m in lines(base/"probe_manifest.jsonl") for p in m["probes"]}
        assert len(expected)==len(rows)==len(probes)==complete["menus"]
        shapes=Counter()
        workers=Counter()
        for r in rows:
            key=(r["dataset"],r["qid"],r["probe_id"])
            ref=expected.pop(key); p=probes.pop(key)
            assert r["order"]==p["order"] and r["display"]==r["returned_keys"]==p["display"]
            assert r["tokens"]==ref["tokens"] and r["input_ids_sha256"]==ref["input_ids_sha256"]
            assert r["status"]=="ok" and r["forwards"]==2 and r["run_id"]==complete["run_id"]
            assert len(r["logits"])==len(r["order"]) and all(map(math.isfinite,r["logits"]))
            shapes[len(r["order"])]+=1
            workers[r["worker"]]+=1
        assert not expected and not probes
        report["stages"][part]=dict(menus=len(rows),menu_sizes=dict(shapes),device_counts=dict(workers),
            device_preflight={k:json.loads((base/(k+".json")).read_bytes())["preflight"] for k in workers},
            backbone_forwards=sum(r["forwards"] for r in rows),processed_tokens=sum(r["processed_tokens"] for r in rows),
            synchronized_model_seconds=sum(r["seconds"] for r in rows),encodings_sha256=file_sha(base/"expected_encodings.jsonl"),
            responses_sha256=complete["responses_sha256"])
    report["total"]={k:sum(s[k] for s in report["stages"].values()) for k in
                     ("menus","backbone_forwards","processed_tokens","synchronized_model_seconds")}
    atomic(folder/"probability_collection_audit.json",(json.dumps(report,indent=2)+"\n").encode())
    print(report["total"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("encode","verify"))
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--stage",choices=("old","new"))
    args=parser.parse_args()
    if args.action=="encode":
        if not args.stage:
            parser.error("--stage is required for encode")
        encode_stage(args.root.resolve(),args.folder.resolve(),args.stage)
    else:
        verify(args.folder.resolve())
