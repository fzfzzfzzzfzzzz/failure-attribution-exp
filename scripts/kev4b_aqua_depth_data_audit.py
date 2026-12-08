"""Reconstruct the frozen source rows and verify question and template separation independently."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.sparse import csr_matrix

from choice_response_data import INSTRUCTION, ROOT, frozen_write, norm
from kev4b_invariance_replication_data import number_template
from kev4b_signal_newdata import words


DIR=ROOT/"results/kev4b_aqua_depth_20261202"
CACHE=ROOT/".cache/kev_mcq_sources"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def overlap(seqs, protected):
    # Check for >= 0.85 four-gram Jaccard by sparse binary set intersections,
    # independently of the sampling index. Rows can contain repeated word grams.
    grams={}
    offsets=[0]
    cols=[]
    for tokens in seqs+protected:
        values={tokens[i:i+4] for i in range(len(tokens)-3)} if len(tokens)>=4 else {tokens}
        cols.extend(grams.setdefault(v,len(grams)) for v in values)
        offsets.append(len(cols))
    n=len(offsets)-1
    mat=csr_matrix((np.ones(len(cols),dtype=np.int32),cols,offsets),shape=(n,len(grams)))
    shared=(mat[:len(seqs)] @ mat.T).tocoo()
    # Exclude only the diagonal or reversed counterparts of identical index pairs.
    i,j,k=shared.row,shared.col,shared.data
    size=np.diff(offsets)
    hits=(j>i) & (20*k >= 17*(size[i]+size[j]-k))
    return int(hits.sum())


def exact_in_archives(public):
    roots=["results","data","research","reports","paper","build"]
    globs=["*.json","*.jsonl","*.csv","*.tsv","!results/kev4b_aqua_depth_20261202/**"]
    rg=["rg","--no-ignore","--hidden",*[s for glob in globs for s in ("-g",glob)]]
    patterns=set()
    for q in public:
        s=q["evidence"]
        for escaped in (True,False):
            patterns.add(json.dumps(s,ensure_ascii=escaped)[1:-1])
        if "\n" not in s and "\r" not in s:
            patterns.add(s)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"questions.txt"
        p.write_text("\n".join(sorted(patterns))+"\n",encoding="utf8")
        scan=subprocess.run([*rg,"-l","-F","-f",str(p),*roots],cwd=ROOT,capture_output=True)
        assert scan.returncode in (0,1),scan.stderr.decode()
    return [s.decode() for s in scan.stdout.splitlines()]


def main():
    meta=json.loads((DIR/"data_manifest.json").read_bytes())
    anchor=json.loads((DIR/"history_audit.json").read_bytes())
    seed, data = meta["seed"], []
    for name in ("train","test"):
        public=read(DIR/f"{name}_inputs.jsonl")
        keys=read(DIR/f"{name}_labels.jsonl")
        assert [q["qid"] for q in public]==[q["qid"] for q in keys]
        assert len(set(q["group"] for q in public))==len(public)
        data.extend(zip(public,[k["gold"][0] for k in keys],strict=True))
    source=read(CACHE/"aqua_train_26b64ed.jsonl")
    hist_ids=set()
    for entry in anchor["matched_files"]:
        hist_ids.update(int(s) for s in re.findall(rb"\btrain:([0-9]+)\b",(ROOT/entry).read_bytes()))
    assert len(hist_ids)==anchor["distinct_prior_train_ids"]
    protected=[source[i-1]["question"] for i in hist_ids]
    for split in ("dev","test"):
        protected.extend(r["question"] for r in read(CACHE/f"aqua_{split}_26b64ed.jsonl"))
    public=[q for q,_ in data]
    ids=[int(q["qid"].split(":")[1]) for q in public]
    assert len(set(ids))==len(ids)==2200 and not (set(ids)&hist_ids)
    hashes=[]
    for (q,y), idx in zip(data,ids,strict=True):
        upstream=source[idx-1]
        assert q["evidence"]==upstream["question"] and y==upstream["correct"]
        assert q["candidates"]==[{"id":c,"text":text[2:].strip()} for c,text in zip("ABCDE",upstream["options"],strict=True)]
        assert all(text[:2]==c+")" for c,text in zip("ABCDE",upstream["options"],strict=True))
        assert q["instruction"]==INSTRUCTION and q["source_split"]=="train"
        assert set(q)=={"dataset","qid","group","split","source_split","evidence","instruction","question_id","candidates"}
        hashes.append(hashlib.sha256(f"{seed}|AQuA-RAT|{q['qid']}".encode()).digest())
    assert hashes==sorted(hashes)
    texts=[q["evidence"] for q in public]
    comparisons=len(texts)*len(protected)+len(texts)*(len(texts)-1)//2
    matches={}
    for name,method in (("words",words),("number_template",number_template)):
        m=overlap([method(s) for s in texts],[method(s) for s in protected])
        assert not m
        matches[name]=m
    literal_hits=exact_in_archives(public)
    audit={"source_verbatim_stems_and_options":len(public),"source_keys_match":len(public),
           "training_and_evaluation_unique":len(set(ids)),"group_overlap":len(public)-len({q["group"] for q in public}),
           "matched_prior_source_ids":len(set(ids)&hist_ids),"fixed_hash_order_checked":True,
           "protected_source_rows":len(protected),"jaccard_pairs_checked_per_representation":comparisons,
           "different_dataset_or_item_pairs_at_threshold":matches,
           "fixed_string_archive_hits":literal_hits,"literal_scan":"Outside official cache and current study, search JSON-escaped and raw complete selected stems in previous structured project files. Short math question substrings may be present in an unrelated longer document.",
           "source_sha256":meta["source"]["sha256"],"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    frozen_write(DIR/"independent_data_audit.json",(json.dumps(audit,ensure_ascii=False,indent=2)+"\n").encode())
    print(audit)


if __name__=="__main__":
    main()
