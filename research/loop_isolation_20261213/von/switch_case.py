"""Post-hoc CPU check of any Top-1 change while the original winner survives."""
from reference import CACHE, HERE, IN, Tokenizer, digest, evaluate, json, pack, read, torch


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    base=HERE/"raw_fp32"
    setup=json.loads((base/"setup.json").read_bytes())
    assert digest(IN)==setup["input_sha256"]
    for f,h in setup["weights"].items():
        assert digest(CACHE/f)==h
    pred=base/"predictions.jsonl"
    assert digest(pred)==json.loads((base/"complete.json").read_bytes())["predictions_sha256"]
    data={(r["qid"],r["arm"]):r for r in read(pred)}
    rows=[r for r in read(IN) if data[r["qid"],"original"]["choice"] in r["views"]["single"]
          and data[r["qid"],"original"]["choice"]!=data[r["qid"],"single"]["choice"]]
    tok=Tokenizer.from_file(str(CACHE/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    w=torch.load(CACHE/"option_marker.pt", map_location="cpu", weights_only=True, mmap=True)
    config=json.loads((CACHE/"config.json").read_bytes())
    checks=[]
    for row in rows:
        q=row["qid"]
        orig=data[q,"original"]
        old,new=orig["choice"],data[q,"single"]["choice"]
        for mode,arm in (("raw","original"),("raw","single"),("anchor","single")):
            ids=pack(tok,row,arm)
            marks=[i for i,k in enumerate(ids) if k==tok.token_to_id("[MASK]")]
            assert len(marks)==len(row["views"][arm]) and ids.count(tok.token_to_id("[SEP]"))==2
            anchor=None if mode=="raw" else orig["input_tokens"]-1
            z=evaluate(w,config,ids,marks,anchor)
            scores=dict(zip(row["views"][arm],z,strict=True))
            choice=max(scores,key=scores.get)
            ref=data[q,arm] if mode=="raw" else orig
            points=dict(zip(ref["order"],ref["logits"],strict=True))
            error=max(abs(scores[k]-points[k]) for k in scores)
            assert error<1e-3 and choice==ref["choice"]
            item=dict(qid=q,mode=mode,arm=arm,choice=choice,old=old,new=new,
                      old_minus_new=scores[old]-scores[new],error_vs_gpu_raw_or_original=error,
                      scores=scores)
            print(item,flush=True)
            checks.append(item)
    results=dict(script=digest(HERE/"switch_case.py"),reference=digest(HERE/"reference.py"),
                 selected_by="original winner survives but changes after deletion",checks=checks)
    (HERE/"switch_case.json").write_bytes((json.dumps(results,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
