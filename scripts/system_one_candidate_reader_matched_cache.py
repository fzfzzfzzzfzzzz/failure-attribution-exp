"""Reproduce the physical training-cache batches for the 48 public primary dev questions on GPU1."""
from contextlib import ExitStack
from pathlib import Path

from system_one_candidate_reader_online import BRANCHES, OUT, RUN, SEEDS, Online, key, output, pack, saved_cache
from system_one_d123_features import CACHE, immutable_json, load, prepare, read, sha


def main():
    ids={key(q) for q in read(RUN/"data/dev_primary.jsonl")}
    public=Path("results/system_one_d123_20261202/real_train.jsonl")
    questions={key(q):q for q in read(public)}
    historical=saved_cache(ids)
    records=[]
    groups=[]
    with ExitStack() as stack:
        tok,kev,identity=load(1,stack)
        import torch
        from system_one_candidate_reader_model import load_deployment
        reader=Online(tok,kev)
        heads={f"{b}_s{s}":load_deployment(RUN/f"fit/checkpoints/{b}_s{s}.pt","cuda") for b in BRANCHES for s in SEEDS}
        for shard in (0,1):
            rows=read(CACHE/f"real_train/rows_{shard}.jsonl")
            start=0
            while start<len(rows):
                n,t=rows[start]["batch_shape"]
                batch=rows[start:start+n]
                start+=n
                assert len(batch)==n and all(q["batch_shape"]==[n,t] for q in batch)
                if not ids.intersection(key(q) for q in batch):
                    continue
                items=[prepare(questions[key(q)],tok,kev) for q in batch]
                assert max(len(q.enc["ids"]) for q in items)==t
                features=reader.tap(items)
                groups.append(dict(shard=shard,shape=[n,t],qids=[q["qid"] for q in batch]))
                for q,live in zip(batch,features,strict=True):
                    k=key(q)
                    if k not in ids:continue
                    ref,shape=historical[k]
                    assert shape==[n,t] and list(live[3].shape)==[len(q["order"])]
                    cached=(ref["decision"][-1].cuda(),ref["candidates"][-1].cuda(),
                            torch.cat((ref["memory"][2],ref["memory"][3])).cuda(),ref["native_logits"].cuda())
                    fn=("decision32","candidate32","memory16_24","native")
                    error={f:(a.float()-b.float()).abs().max().item() for f,a,b in zip(fn,live,cached,strict=True)}
                    a_pack=pack([live]);b_pack=pack([cached])
                    scores={}
                    for name,head in heads.items():
                        a=head(*a_pack)[0];b=head(*b_pack)[0]
                        scores[name]=dict(max_abs=(a-b).abs().max().item(),same=a.argmax().item()==b.argmax().item())
                    records.append(dict(dataset=q["dataset"],qid=q["qid"],shape=shape,feature_error=error,score_error=scores))
    assert len(records)==len(ids)==48 and {key(r) for r in records}==ids
    output(OUT/"matched_shape_parity.jsonl",records)
    summary=dict(groups=groups,questions=len(records),features_equal=sum(not any(r["feature_error"].values()) for r in records),
                 max_feature_error={k:max(r["feature_error"][k] for r in records) for k in records[0]["feature_error"]},
                 max_head_error=max(e["max_abs"] for r in records for e in r["score_error"].values()),
                 head_predictions_equal=sum(e["same"] for r in records for e in r["score_error"].values()),
                 public_sha256=sha(public),rows_sha256=sha(OUT/"matched_shape_parity.jsonl"),code_sha256=sha(Path(__file__)),
                 identity=identity)
    immutable_json(OUT/"matched_shape_complete.json",summary)
    print("MATCHED",len(groups),summary["features_equal"],summary["max_feature_error"],summary["max_head_error"],flush=True)


if __name__=="__main__":
    main()
