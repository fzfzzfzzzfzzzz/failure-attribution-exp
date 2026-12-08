"""Cross-check trained deployment predictions against the saved feature evaluator on matched batches."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import json

from system_one_d123_benchmark import padded
from system_one_d123_features import CACHE,RUN,Extractor,immutable_json,jsonline,load,prepare,read,sha


def main(gpu):
    with ExitStack() as stack:
        tok,model,ident=load(gpu,stack)
        import torch
        from system_one_d123_model import load_deployment
        extractor=Extractor(model)
        root=CACHE.parent
        models={m:root/("train_k4" if "k4" in m else "train") for m in
                ("M1","M2","M3","M4","M5","M3k4","M4k4")}
        heads={m:load_deployment(d/"checkpoints"/f"synth_{m}_s101.pt","cuda") for m,d in models.items()}
        rows=[]
        for split in ("dev","variants_dev","who_regression"):
            stage=CACHE/split
            group_size=read(stage/"rows_0.jsonl")[0]["batch_shape"][0]
            cached=torch.load(sorted(stage.glob("w0_*.pt"))[0],map_location="cpu",weights_only=True)[:group_size]
            public={r["qid"]:r for r in read(RUN/f"{split}.jsonl")}
            inputs=[prepare(public[c["qid"]],tok,model) for c in cached]
            _,live_feats,nf=extractor.run(inputs,"last")
            assert nf==1
            live=padded(live_feats)
            cached_live=padded([{k:r[k].to("cuda") for k in ("memory","decision","candidates","native_logits")}
                                for r in cached])
            assert all(torch.equal(a,b) for a,b in zip(live,cached_live,strict=True))
            for m,d in models.items():
                archive=d/"predictions"/split/f"synth_{m}_s101.jsonl"
                prior={r["qid"]:r for r in read(archive)} if archive.exists() else {}
                z=heads[m](*live)
                zc=heads[m](*cached_live)
                assert torch.equal(z,zc)
                for j,it in enumerate(inputs):
                    k=len(it.order)
                    actual=z[j,:k].cpu()
                    qid=it.q["qid"]
                    o=dict(dataset=it.q["dataset"],qid=qid,order=it.order,split=split,method=m,group_size=group_size,
                           native_logits=live_feats[j]["native_logits"].tolist(),live_logits=actual.tolist(),
                           prediction=it.order[actual.argmax().item()],cached_live_max_abs=0.)
                    if prior:
                        old=prior[qid]
                        assert old["order"]==it.order
                        o.update(stored_prediction=old["prediction"],same_stored=old["prediction"]==o["prediction"],
                                 archived_score_max_abs=(actual-torch.tensor(old["logits"])).abs().max().item())
                    rows.append(o)
        out=RUN/"deployment_parity"
        out.mkdir(exist_ok=True)
        with (out/"replay.jsonl").open("x",encoding="utf8") as f:
            for r in rows: f.write(jsonline(r)+"\n")
        matched=[r for r in rows if "same_stored" in r]
        immutable_json(out/"summary.json",dict(forward_calls_per_batch=1,replays=len(rows),
            matched_external_records=len(matched),external_argmax_agreements=sum(r["same_stored"] for r in matched),
            max_abs_against_archived_batch=max(r["archived_score_max_abs"] for r in matched),
            same_padded_cache_exact_all=True,sha=sha(out/"replay.jsonl"),identity=ident))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("--gpu",type=int,required=True)
    main(cli.parse_args().gpu)
