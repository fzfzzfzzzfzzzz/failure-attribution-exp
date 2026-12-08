"""Replay a fixed native padded batch, its singletons and stock serving on dev features."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from system_one_d123_features import CACHE,RUN,Extractor,describe,immutable_json,jsonline,load,prepare,read,sha
from system_one_recovery_native import Reader


def main(gpu,splits):
    with ExitStack() as stack:
        tok,model,identity=load(gpu,stack)
        import torch
        extractor=Extractor(model)
        service=Reader(tok,model,stack)
        rows=[]
        stage_stats={}
        for split in splits:
            cache=CACHE/split
            assert (cache/"complete.json").is_file()
            chunk=sorted(cache.glob("w0_*.pt"))[0]
            stored=torch.load(chunk,map_location="cpu",weights_only=True)
            ids={(q["dataset"],q["qid"]):q for q in read(RUN/(split+".jsonl"))}
            index=read(cache/"rows_0.jsonl")
            count=index[0]["batch_shape"][0]
            batch=[prepare(ids[r["dataset"],r["qid"]],tok,model) for r in stored[:count]]
            assert [(q.q["dataset"],q.q["qid"]) for q in batch]==[(q["dataset"],q["qid"]) for q in index[:count]]
            z,features,passes=extractor.run(batch)
            raw_logits=model.forward_batch([q.enc for q in batch])
            z_last,last,passes_final=extractor.run(batch,"last")
            assert passes==passes_final==1
            offsets={}
            for it,r,cached,feat,z_native,z_live,f_last in zip(batch,z,stored[:count],features,raw_logits,z_last,last,strict=True):
                semantics=["memory","decision","candidates","native_logits"]
                delta={field:(feat[field].cpu().float()-cached[field].float()).abs().max().item() for field in semantics}
                assert max(delta.values())==0 and torch.equal(r,z_native[0]) and torch.equal(r,z_live)
                assert all(torch.equal(feat[f][-1],f_last[f][0]) for f in semantics[:-1])
                assert cached["memory_spans"]==describe(it)["memory_spans"]
                # Offsets, raw hidden rows and logits come from the same execution.
                manual=model.head(feat["decision"][-1].float(),feat["candidates"][-1].float())
                assert torch.equal(manual,r)
                single,_,_=extractor.run([it],"last")
                independent=model.forward_batch([it.enc])[0][0]
                assert torch.equal(single[0],independent)
                serving=service.serve(it.enc)[0]
                diff=(torch.tensor(serving)-single[0].cpu()).abs().max().item()
                entry=dict(dataset=it.q["dataset"],qid=it.q["qid"],split=split,source_chunk=chunk.name,
                           order=it.order,tokens=len(it.enc["ids"]),batch_size=count,cache_max_diff=delta,
                           cached_logits=r.tolist(),live_single_logits=single[0].tolist(),serving_logits=serving,
                           single_vs_service_max=diff,single_vs_batch_max=(single[0]-r).abs().max().item(),
                           same_single_batch=single[0].argmax().item()==r.argmax().item(),
                           same_single_service=single[0].argmax().item()==serving.index(max(serving)))
                rows.append(entry)
            stage_stats[split]=dict(questions=count,batch_size=count)
        out=RUN/"feature_audit";out.mkdir(exist_ok=True)
        with (out/"replay.jsonl").open("x",encoding="utf8") as f:
            for row in rows:f.write(jsonline(row)+"\n")
        immutable_json(out/"metadata.json",dict(n=len(rows),stages=stage_stats,rows=sha(out/"replay.jsonl"),
             single_batch_agree=sum(q["same_single_batch"] for q in rows),
             single_serve_agree=sum(q["same_single_service"] for q in rows),
             max_single_batch=max(q["single_vs_batch_max"] for q in rows),
             max_single_serve=max(q["single_vs_service_max"] for q in rows),
             identical_cached_same_batch=True,identical_disabled_vs_native=True,
             identical_manual_head=True,identical_last_only_vs_all_layers=True,identity=identity))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--gpu",type=int,required=True)
    cli.add_argument("--splits",nargs="+",default=["dev","variants_dev","real_train","who_regression"])
    a=cli.parse_args();main(a.gpu,a.splits)
