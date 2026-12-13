"""Deterministic loss, gradient, isolation and gate checks. No evaluation data."""
from methods import *
def main():
    torch.manual_seed(104)
    torch.set_num_threads(2)
    rng=np.random.default_rng(99)
    z=np.array([6.,4.,1.,0.,2.])
    gold=np.array([False,False,True,True,False])
    m,c=pairs_for(z,gold,rng)
    assert c["two_earlier"] and c["mixed"] and not c["two_later"]
    for i in [2,3]:
        np.testing.assert_allclose(m["time"][i],[.25,.125,0.,0.,.125])
        np.testing.assert_allclose(m["hard"][i],[.25,.25,0.,0.,0.])
    a,b=pairs_for(z[:3],np.array([True,False,True]),rng)
    for x in a.values(): np.testing.assert_allclose(x[:,1],[.5,0.,.5])
    z0=torch.tensor([list(z)+[-torch.inf]],requires_grad=True)
    y=torch.tensor([gold.tolist()+[False]])
    v=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
    loss,_,rank=objective(z0,y,v,F.pad(torch.tensor(m["time"])[None],(0,1,0,1)))
    expected=sum(np.logaddexp(0,z[j]-z[i])*w for (i,j),w in np.ndenumerate(m["time"]))
    assert np.isclose(rank.item(),expected)
    loss.sum().backward()
    assert (z0.grad[y]<0).all() and (z0.grad[~y & v]>0).all() and z0.grad[~v].eq(0).all()
    x,o,q,h=[torch.randn(*s) for s in ((3,6,D),(3,6,D),(3,D),(3,D))]
    full=torch.arange(6).expand(3,-1)
    keep=torch.tensor([[5,3],[0,1],[2,0]])
    valid=full<torch.tensor([[6],[2],[3]])
    filt=torch.zeros_like(valid).scatter_(1,keep,True)
    for name in HEADS:
        net=make(name).eval()
        args=(x,o,q,h,valid,full)
        base=net(*args)
        if name in K:
            assert torch.equal(base,net.base(*args))
            with torch.no_grad(): nn.init.normal_(net.reader[-1].weight,std=.12)
            base=net(*args)
            if name=="k_local": assert torch.equal(base,net(*args,mode="swap"))
            else: assert not torch.equal(base,net(*args,mode="swap"))
            assert (base-net.base(*args)).abs().max()<=2.
        base[valid].square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        if name not in SHARED:
            edited=net(x,o.masked_fill(~filt[:,:,None],torch.nan),q*torch.nan,h,valid,keep)
            torch.testing.assert_close(edited,base.gather(1,keep),rtol=1e-5,atol=1e-5)
    print("Passed",len(HEADS),"model checks, multi-label, unequal bins, null memory, and gradient checks")
if __name__=="__main__": main()
