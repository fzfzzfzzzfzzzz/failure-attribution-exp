"""Read-only, checksummed trace features. No evaluation labels are needed."""
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import torch
from readout import D
HERE=Path(__file__).resolve().parent
DATA=HERE/"frozen"
OUT=HERE/"learned"
SPLITS=("ww","dev","test","framework_holdout")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def dump(path,obj):
    path.write_bytes((json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode())

def inputs(final=True):
    proto=json.loads((DATA/"protocol.json").read_bytes())
    assert sha(DATA/"inputs.jsonl")==proto["inputs"] and sha(HERE/"extract.py")==proto["extract"]
    assert sha(HERE/"pro/manifest.json")==proto["pro_manifest"]
    packed=lines(DATA/"inputs.jsonl")
    assert len(packed)==len(set(x["qid"] for x in packed))==proto["n"]
    records={s:[] for s in proto["counts"]}
    for i in range(3):
        path=DATA/f"part{i:02}.jsonl"
        info=json.loads(path.with_suffix(".json").read_bytes())
        ident=info["identity"]
        assert ident["protocol"]==sha(DATA/"protocol.json")
        assert ident["index"]==i and ident["shards"]==3
        assert all(ident["meta"][k]==v for k,v in proto["checkpoint"].items())
        rows=lines(path)
        if final:
            assert len(rows)==info["rows"]==ident["n"] and sha(path)==info["sha256"]
        for j,row in enumerate(rows):
            x=packed[i+3*j]
            assert row["qid"]==x["qid"] and row["split"]==x["split"] and row["order"]==list(x["menu"])
            assert row["file"]==f"{j:05}.npy"
            row["key"]=f"hidden{i:02}/"+row["file"]
            records[x["split"]].append(row)
    for s,rows in records.items():
        rows.sort(key=lambda r:r["qid"])
        if final: assert len(rows)==proto["counts"][s]
    return records

class Bank:
    def __init__(self,records,split,device):
        self.rows=rows=records[split]
        self.n=n=len(rows)
        self.k=k=np.array([len(r["order"]) for r in rows])
        width=int(max(k))
        self.device=device
        x=np.zeros((n,2*width+2,D),np.float16)
        with zipfile.ZipFile(DATA/(split+".zip")) as z:
            assert len(z.namelist())==n and set(z.namelist())=={r["key"] for r in rows}
            for i,row in enumerate(rows):
                raw=z.read(row["key"])
                assert hashlib.sha256(raw).hexdigest()==row["feature_sha256"]
                values=np.load(io.BytesIO(raw),allow_pickle=False)
                l=k[i]
                assert values.shape==(2*l+2,D) and values.dtype==np.float16 and np.isfinite(values).all()
                x[i,:l]=values[:l]
                x[i,width:width+l]=values[l:-2]
                x[i,-2:]=values[-2:]
        self.x=torch.from_numpy(x).to(device=device,dtype=torch.float32)
        self.valid=torch.as_tensor(np.arange(width)[None,:]<k[:,None],device=device)
        self.gold=None
        if split in ("train","dev"):
            path=HERE/"pro"/split/"labels.jsonl"
            meta=json.loads((HERE/"pro/manifest.json").read_bytes())["partitions"][split]
            assert sha(path)==meta["labels_sha256"]
            labels={y["qid"]:set(y["gold"]) for y in lines(path)}
            assert len(labels)==meta["n"]==n
            self.gold=torch.zeros_like(self.valid,device="cpu")
            for i,r in enumerate(rows):
                gold=labels[r["qid"]]
                assert gold and gold<=set(r["order"])
                self.gold[i,[r["order"].index(s) for s in gold]]=True
            self.gold=self.gold.to(device=device)
    def batch(self,ii):
        w=self.valid.size(1)
        l=int(self.k[ii].max())
        ix=torch.as_tensor(ii,device=self.device,dtype=torch.long)
        x=self.x.index_select(0,ix)
        indices=torch.arange(l,device=self.device).expand(len(ii),-1)
        return (x[:,:l],x[:,w:w+l],x[:,-2],x[:,-1],self.valid.index_select(0,ix)[:,:l],indices),(
            self.gold.index_select(0,ix)[:,:l] if self.gold is not None else None)
    def batches(self,bs,random=None):
        ix=np.arange(self.n) if random is None else random.permutation(self.n)
        for j in range(0,self.n,bs):
            ii=ix[j:j+bs]
            yield (ii,*self.batch(ii))
