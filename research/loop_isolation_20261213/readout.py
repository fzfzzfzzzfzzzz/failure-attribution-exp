"""Trainable heads over frozen KEV features. No full-list normalization is used inside an independent score."""
import math
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

D=2560
WIDTH=64
METHODS=("pointer","plain_shared","plain_ind","shared1","shared3","ind1","ind3","untied3","trace3")
SEEDS=(41,42,43)
SHARED=("pointer","plain_shared","shared1","shared3")
ROOT=Path(__file__).resolve().parents[2]


def gather_rows(t,idx):
    return t.gather(1,idx[:,:,None].expand(-1,-1,t.shape[-1]))


class Pointer(nn.Module):
    """The original 256-d KEV query/key projections, adapted with no backbone updates."""
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(D,256)
        self.k=nn.Linear(D,256)
        f=ROOT/"models/kev-4b/head.pt"
        assert hashlib.sha256(f.read_bytes()).hexdigest()=="dd633435998ecc751ac538717a3742e32149500fabf7d7276287dbf0693f347c"
        self.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["head"])

    def forward(self,steps,opts,shared,context,valid,indices,**kw):
        q=self.q(shared).unsqueeze(1)
        k=self.k(gather_rows(opts,indices))
        return (q*k).sum(-1)/16


class EvidenceBlock(nn.Module):
    """Attend to earlier and later *messages*, with separate softmaxes and a zero null value."""
    def __init__(self,w):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.query=nn.Linear(w,2*w,bias=False)
        self.key=nn.Linear(w,w,bias=False)
        self.value=nn.Linear(w,w,bias=False)
        self.mix=nn.Sequential(nn.Linear(3*w,2*w),nn.GELU(),nn.Dropout(.10),nn.Linear(2*w,w))
        self.ff=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Dropout(.10),nn.Linear(2*w,w))

    def forward(self,h,mem,earlier,later):
        x=self.norm(h)
        a,b=self.query(x).chunk(2,-1)
        k=self.key(mem).transpose(1,2)
        v=self.value(mem)
        def attend(q,mask):
            score=(q@k)/math.sqrt(q.shape[-1])
            # Missing past/future is valid. Zero-valued null message has fixed logit 0.
            prob=F.pad(score.masked_fill(~mask,-1e4),(0,1)).softmax(-1)[:,:,:-1]
            return prob@v
        delta=self.mix(torch.cat((x,attend(a,earlier),attend(b,later)),dim=-1))
        return h+delta+self.ff(h+delta)


def norm(x):
    return F.layer_norm(x,(x.shape[-1],))


class Reader(nn.Module):
    def __init__(self,method):
        super().__init__()
        assert method in METHODS and method!="pointer"
        self.method=method
        self.rounds=0 if method.startswith("plain") else int(method[-1])
        w=WIDTH
        self.option=nn.Linear(D,w,bias=False) if method!="trace3" else None
        self.query=nn.Linear(D,w,bias=False)
        self.out=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(.1),nn.Linear(w,1))
        self.dropout=nn.Dropout(.12)
        if self.rounds:
            self.message=nn.Linear(D,w,bias=False)
            self.blocks=nn.ModuleList([EvidenceBlock(w) for _ in range(3 if method=="untied3" else 1)])

    def forward(self,steps,opts,shared,context,valid,indices,swap=False,rounds=None):
        # Full chronology and its mask never change when an answer is removed.
        # 'indices' lists only the candidates to score. No operation reduces over them.
        q=shared if self.method in SHARED else context
        h=self.query(self.dropout(norm(q)))[:,None,:]
        if self.option is not None:
            h=h+self.option(self.dropout(norm(gather_rows(opts,indices))))
        if self.rounds:
            mem=self.message(self.dropout(norm(steps)))
            h=h+gather_rows(mem,indices)
            t=torch.arange(steps.shape[1],device=h.device)
            earlier=(t[None,None,:]<indices[:,:,None]) & valid[:,None,:]
            later=(t[None,None,:]>indices[:,:,None]) & valid[:,None,:]
            if swap:
                # Ablation: keep each target's local vector, shift only the evidence memory by one.
                perm=(t[None,:]+1)%valid.sum(1,keepdim=True)
                mem=gather_rows(mem,perm)
            total=self.rounds if rounds is None else rounds
            for j in range(total):
                block=self.blocks[j if self.method=="untied3" else 0]
                h=h+(block(h,mem,earlier,later)-h)/total
        return self.out(h).squeeze(-1)


def create(name):
    return Pointer() if name=="pointer" else Reader(name)
