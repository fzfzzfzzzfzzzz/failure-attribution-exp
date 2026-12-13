"""Data-independent invariant, objective and gradient tests."""
import torch
from readout import create,SHARED,METHODS,D
from timeline import NAMES,Timeline
from train import loss_stats,score
def check():
    torch.manual_seed(9)
    torch.set_num_threads(2)
    b,l=3,7
    s,o,q,c=[torch.randn(*shape) for shape in ((b,l,D),(b,l,D),(b,D),(b,D))]
    axis=torch.arange(l).expand(b,-1)
    valid=axis<torch.tensor([[7],[4],[3]])
    keep=torch.tensor([[5,4,2],[1,0,2],[1,2,0]])
    keep_mask=torch.zeros_like(valid).scatter_(1,keep,True)
    gold=(axis==0)|(axis==1)
    for name in (*METHODS,*NAMES):
        model=(create(name) if name in METHODS else Timeline(name))
        args=(s,o,q,c,valid,axis)
        nll,_=loss_stats(score(model,args),gold)
        nll.mean().backward()
        assert torch.isfinite(nll).all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()),name
        if name in SHARED: continue
        model.eval()
        with torch.no_grad():
            before=model(*args)
            masked=o.masked_fill(~keep_mask[...,None],torch.nan)
            view=model(s,masked,q*torch.nan,c,valid,keep)
            torch.testing.assert_close(before.gather(1,keep),view,rtol=1e-5,atol=1e-6)
            for i in range(b):
                k=int(valid[i].sum())
                reduced=model(s[i:i+1,:k],o[i:i+1,:k],q[i:i+1],c[i:i+1],valid[i:i+1,:k],axis[i:i+1,:k])
                torch.testing.assert_close(reduced[0],before[i,:k],rtol=1e-5,atol=1e-5)
            if name in NAMES and "direct" not in name:
                raw=super(Timeline,model).forward(*args)
                p=(raw-2).sigmoid()
                for i in range(b):
                    k=int(valid[i].sum())
                    survival=1
                    for j in (range(k-1,-1,-1) if name=="reverse" else range(k)):
                        torch.testing.assert_close(before[i,j].exp(),survival*p[i,j])
                        survival=survival*(1-p[i,j])
                    torch.testing.assert_close(before[i,:k].exp().sum(),1-survival)
    print("ok",len(METHODS)+len(NAMES),"heads")
if __name__=="__main__": check()
