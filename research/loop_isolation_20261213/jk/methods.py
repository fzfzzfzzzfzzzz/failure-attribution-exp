"""Same-score initialization, cached evidence residuals, and matched ranking controls."""
from pathlib import Path
import sys
JK=Path(__file__).resolve().parent
sys.path.insert(0,str(JK.parent))
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from readout import D,Pointer,gather_rows,norm
from route import IndependentPointer
from train import loss_stats

HEADS=("j0","j1","j2","j3","s0","s1","s2","j4","k0","k3","k_local","k_shared")
SHARED=("s0","s1","s2","j4","k_shared")
K=("k0","k3","k_local","k_shared")
RANK={
    "j0":"none","s0":"none","k0":"none","j1":"random","s1":"random",
    "j2":"hard","s2":"hard","j3":"time","j4":"time","k3":"time",
    "k_local":"time","k_shared":"time",
}
RANK_SCALE=0.5
W=64

class Residual(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in K
        self.name=name
        self.base=Pointer() if name in SHARED else IndependentPointer()
        self.mem=nn.Linear(D,W,bias=False)
        self.opt=nn.Linear(D,W,bias=False)
        self.ctx=nn.Linear(D,W,bias=False)
        self.normalize=nn.LayerNorm(W)
        self.q=nn.Linear(W,W*2,bias=False)
        self.k=nn.Linear(W,W,bias=False)
        self.v=nn.Linear(W,W,bias=False)
        self.reader=nn.Sequential(nn.Linear(3*W,W),nn.GELU(),nn.Dropout(.1),nn.Linear(W,2))
        nn.init.zeros_(self.reader[-1].weight)
        with torch.no_grad():
            self.reader[-1].bias.copy_(torch.tensor([-1.5,0.]))

    def forward(self,steps,opts,shared,context,valid,indices,mode="all",parts=False):
        base=self.base(steps,opts,shared,context,valid,indices)
        if mode=="base":
            return base
        x=shared if self.name in SHARED else context
        mem=self.mem(norm(steps))
        here=gather_rows(mem,indices)
        state=self.normalize(here+self.opt(norm(gather_rows(opts,indices)))+self.ctx(norm(x))[:,None,:])
        q1,q2=self.q(state).chunk(2,-1)
        t=torch.arange(mem.size(1),device=mem.device)[None,None,:]
        target=indices[...,None]
        if self.name=="k_local":
            earlier=later=(t==target)
        else:
            earlier=t<target
            later=t>target
        if mode=="swap":
            # Reverse the two temporal channels. Same evidence vectors, target and support.
            earlier,later=later,earlier
        if mode=="empty":
            earlier,later=torch.zeros_like(earlier),torch.zeros_like(later)
        keys=self.k(mem).transpose(1,2)
        values=self.v(mem)
        def read(q,mask):
            z=(q@keys)/math.sqrt(W)
            z=z.masked_fill(~(mask & valid[:,None,:]),-torch.inf)
            # Zero-valued null prevents NaNs at boundaries and lets the model abstain.
            p=F.pad(z,(0,1)).softmax(-1)[...,:-1]
            return p@values
        gate,delta=self.reader(torch.cat((state,read(q1,earlier),read(q2,later)),dim=-1)).unbind(-1)
        weight=gate.sigmoid()
        correction=weight*2*delta.tanh()
        if parts: return base,weight,correction
        return base+correction

def make(name):
    if name not in HEADS: raise ValueError(name)
    if name in K: return Residual(name)
    return Pointer() if name in SHARED else IndependentPointer()

def pairs_for(z,gold,rng):
    """Return dense [positive,negative] tables; sum per sample is always one."""
    k=len(z)
    pos=np.flatnonzero(gold)
    neg=sorted(np.flatnonzero(~gold),key=lambda j:(-z[j],j))
    assert pos.size and neg and np.isfinite(z).all()
    matrices={m:np.zeros((k,k),np.float64) for m in ("random","hard","time")}
    support=dict(two_earlier=False,mixed=False,two_later=False,single_negative=len(neg)==1)
    comparisons=0
    for g in pos:
        left=[j for j in neg if j<g]
        right=[j for j in neg if j>g]
        combos=[]
        if len(left)>=2:
            support["two_earlier"]=True
            combos.append(left[:2])
        if left and right:
            support["mixed"]=True
            combos.append([left[0],right[0]])
        if len(right)>=2:
            support["two_later"]=True
            combos.append(right[:2])
        if not combos:
            assert len(neg)==1
            combos=[neg]
        for pair in combos:
            comparisons+=len(pair)
            w=1./len(pos)/len(combos)/len(pair)
            matrices["time"][g,pair]+=w
            matrices["hard"][g,neg[:len(pair)]]+=w
            matrices["random"][g,rng.choice(neg,len(pair),replace=False)]+=w
    for a in matrices.values():
        assert np.isclose(a.sum(),1) and not a[~gold,:].any() and not a[:,gold].any()
        np.testing.assert_allclose(a[pos].sum(1),np.full(len(pos),1/len(pos)),atol=1e-8)
    return matrices,dict(**support,comparisons=comparisons)

def get_pairs(mined,train,seed):
    rng=np.random.default_rng(seed+60000)
    n,w=train.valid.shape
    m={k:np.zeros((n,w,w),np.float32) for k in ("random","hard","time")}
    gold=train.gold.cpu().numpy()
    counts=[]
    for i,z in enumerate(mined):
        k=len(z)
        assert k==train.k[i]
        a,c=pairs_for(np.asarray(z),gold[i,:k],rng)
        counts.append(c)
        for key in m: m[key][i,:k,:k]=a[key]
    d=np.abs(m["time"]-m["hard"]).sum((1,2))/2
    changed=int((d>1e-6).sum())
    audit=dict(n=n,counts={k:int(sum(r[k] for r in counts)) for k in counts[0]},
            time_vs_hard_changed=changed,mean_tv=float(d.mean()),
            unique_pairs={key:int((v>0).sum()) for key,v in m.items()})
    return {k:torch.from_numpy(v).to(train.device) for k,v in m.items()},audit

def objective(z,gold,valid,weights=None):
    nll,hits=loss_stats(z,gold)
    if weights is None:
        return nll,hits,torch.zeros_like(nll)
    s=z.masked_fill(~valid,0.)
    # z_j - z_i, where i is an acceptable label, j is never a label.
    rank=(weights*F.softplus(s[:,None,:]-s[:,:,None])).sum((1,2))
    return nll+RANK_SCALE*rank,hits,rank
