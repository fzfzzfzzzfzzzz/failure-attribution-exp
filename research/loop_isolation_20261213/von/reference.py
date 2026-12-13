"""Independent CPU FP32 check of the shortest trace, without Transformers.

Read the official data-only checkpoint and evaluate ModernBERT's explicit
matmul/softmax equations, instead of using the GPU SDPA adapter in infer.py.
"""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT/".cache/von_20261213"
IN = ROOT/"results/pruning_abcd_20261213/C/inputs.jsonl"


def read(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pack(tok, row, arm):
    # On this trace no literal user-text special tokens are present.
    options = [row["options"][k].strip() for k in row["views"][arm]]
    prefix = (row["instruction"] + " " + row["state"]).strip()
    packed = " ".join([prefix, "[SEP]"]+["[MASK] "+o for o in options])
    return tok.encode(packed).ids


def evaluate(w, config, ids, markers, anchor=None):
    n=len(ids)
    sep=n-1
    # Explicitly fill the accessible blocks instead of comparing group indices.
    allow=torch.zeros(n,n,dtype=torch.bool)
    allow[:,:markers[0]]=True
    allow[:,sep]=True
    pos=torch.arange(n)
    if anchor is not None:
        pos[sep]=anchor
    for a,b in zip(markers,markers[1:]+[sep]):
        allow[a:b,a:b]=True
        pos[a:b]=torch.arange(markers[0],markers[0]+b-a)
    masks={"full_attention":allow,"sliding_attention":allow & ((pos[:,None]-pos[None]).abs()<=64)}
    rotations={}
    for kind,params in config["rope_parameters"].items():
        freq = 1/(params["rope_theta"]**(torch.arange(0,64,2).float()/64))
        angles = torch.outer(pos.float(),freq).repeat(1,2)
        rotations[kind]=angles.cos(),angles.sin()
    def normalize(x,layer):
        return F.layer_norm(x,(x.shape[-1],),w[layer+".weight"],w.get(layer+".bias"))
    def linear(x,layer):
        return F.linear(x,w[layer+".weight"],w.get(layer+".bias"))
    x=normalize(w["encoder.embeddings.tok_embeddings.weight"][ids],"encoder.embeddings.norm")
    for i,kind in enumerate(config["layer_types"]):
        root="encoder.layers."+str(i)+"."
        u=x if i==0 else normalize(x,root+"attn_norm")
        q,k,v=[a.reshape(n,16,64).transpose(0,1) for a in linear(u,root+"attn.Wqkv").chunk(3,-1)]
        cos,sin=rotations[kind]
        def rot(z):
            l,r=z.chunk(2,-1)
            return z*cos + torch.cat((-r,l),-1)*sin
        scores=torch.matmul(rot(q),rot(k).transpose(-1,-2))/8
        scores.masked_fill_(~masks[kind],-torch.inf)
        att=(scores.softmax(-1)@v).transpose(0,1).reshape(n,1024)
        x=x+linear(att,root+"attn.Wo")
        left,right=linear(normalize(x,root+"mlp_norm"),root+"mlp.Wi").chunk(2,-1)
        x=x+linear(F.gelu(left)*right,root+"mlp.Wo")
    h=normalize(normalize(x[markers],"encoder.final_norm"),"scorer.input_norm")
    h=normalize(F.gelu(linear(h,"scorer.dense")),"scorer.norm")
    return linear(h,"scorer.out_proj").flatten().tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    setup = json.loads((HERE/"raw_fp32/setup.json").read_bytes())
    assert digest(IN)==setup["input_sha256"]
    for f,h in setup["weights"].items():
        assert digest(CACHE/f)==h
    dest=HERE/"reference.json"
    if not dest.exists():
        tok=Tokenizer.from_file(str(CACHE/"tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        row=min(read(IN),key=lambda r:(len(pack(tok,r,"original")),r["qid"]))
        w=torch.load(CACHE/"option_marker.pt",map_location="cpu",weights_only=True,mmap=True)
        config=json.loads((CACHE/"config.json").read_bytes())
        results=[]
        for mode,arm in [("raw","original"),("raw","reverse"),("raw","single"),("anchor","single")]:
            ids=pack(tok,row,arm)
            marks=[i for i,k in enumerate(ids) if k==tok.token_to_id("[MASK]")]
            assert len(marks)==len(row["views"][arm]) and ids.count(tok.token_to_id("[SEP]"))==2
            anchor=None if mode=="raw" else len(pack(tok,row,"original"))-1
            z=evaluate(w,config,ids,marks,anchor)
            results.append(dict(qid=row["qid"],mode=mode,arm=arm,order=row["views"][arm],
                                logits=z,ids=len(ids),choice=row["views"][arm][z.index(max(z))]))
            print(mode,arm,len(ids),results[-1]["choice"],flush=True)
        dest.write_bytes((json.dumps(dict(script=digest(Path(__file__)),torch=torch.__version__,
                                          results=results),indent=2,allow_nan=False)+"\n").encode())
    data=json.loads(dest.read_bytes())
    assert data["script"]==digest(Path(__file__))
    checks=[]
    for r in data["results"]:
        directory=HERE/(r["mode"]+"_fp32")
        if not (directory/"complete.json").is_file():
            continue
        preds=directory/"predictions.jsonl"
        assert digest(preds)==json.loads((directory/"complete.json").read_bytes())["predictions_sha256"]
        other,=[x for x in read(preds) if x["qid"]==r["qid"] and x["arm"]==r["arm"]]
        assert r["ids"]==other["input_tokens"] and other["order"]==r["order"] and other["choice"]==r["choice"]
        delta=max(abs(a-b) for a,b in zip(r["logits"],other["logits"],strict=True))
        assert delta<1e-3
        checks.append(dict(mode=r["mode"],arm=r["arm"],same_choice=True,max_abs_delta=delta))
    if len(checks)==4:
        (HERE/"parity.json").write_bytes((json.dumps(checks,indent=2)+"\n").encode())
    print(checks)


if __name__=="__main__":
    main()
