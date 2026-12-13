"""Fast synthetic checks of the new D branches and their paired controls."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refinement import make,ALL,rival_difference
from model import create,Config
from data import view
from replay import intervene


class RefinementChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        mask = torch.tensor([[1,1,1,1],[1,1,0,0],[1,0,0,0]],dtype=torch.bool)
        self.b = dict(steps=torch.randn(3,4,2560), options=torch.randn(3,4,2560),
          decision=torch.randn(3,2560), pointer_q=torch.randn(3,256), ix=torch.arange(4).expand(3,-1),
          mask=mask,valid=mask,base=torch.randn(3,4).masked_fill(~mask,-torch.inf))

    def test_D_exact(self):
        x = make("D")
        prev = create(Config("D"))
        prev.load_state_dict(x.state_dict())
        for a,b in zip(x(self.b)[0],prev(self.b)[0],strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_rivals_use_only_other_valid_candidates(self):
        z = torch.tensor([[10000.,0.,-10.,40.],[10000.,0.,20.,15.],[42.,0.,1.,2.]],requires_grad=True)
        cand = torch.randn(3,4,32)
        valid = self.b["valid"]
        diff = rival_difference(z,cand,valid)
        torch.testing.assert_close(diff[1,0],cand[1,0]-cand[1,1])
        torch.testing.assert_close(diff[1,1],cand[1,1]-cand[1,0])
        torch.testing.assert_close(diff[2,0],torch.zeros(32))
        torch.testing.assert_close(diff[0,0],cand[0,0]-cand[0,3])
        diff.square().sum().backward()
        self.assertTrue(z.grad.isfinite().all())

    def test_paired_first_step_and_detach(self):
        for family in (("D","fixed","reset","detach","one","change"),("rival","rival_fixed")):
            net=make(family[0])
            ref=net(self.b)[0]
            for m in family[1:]:
                other=make(m)
                other.load_state_dict(net.state_dict())
                z=other(self.b)[0]
                torch.testing.assert_close(ref[1],z[1],rtol=0,atol=0)
                if m=="detach":
                    torch.testing.assert_close(ref[-1],z[-1],rtol=0,atol=0)
        for m in ("D","fixed","detach","reset"):
            z=make(m)(self.b)[0]
            gradient = torch.autograd.grad(z[2][self.b["valid"]].sum(), z[1],allow_unused=True)[0]
            self.assertEqual(gradient is None,m in ("fixed","detach"))

    @torch.no_grad()
    def test_intervention_parity(self):
        net=make("D")
        cases=intervene(net,self.b)
        for m,cell in (("fixed","100"),("reset","011"),("one","000"),("D","111")):
            other=make(m)
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(other(self.b)[0][-1],torch.tensor(cases[cell]),rtol=0,atol=0)

    @torch.no_grad()
    def test_permutation_and_padding(self):
        ix=torch.tensor([[3,2,0,1],[1,0,2,3],[0,1,2,3]])
        alt=view(self.b,ix,self.b["mask"])
        for k in ("steps","options"):
            alt[k]=alt[k].masked_fill(~self.b["mask"][...,None],-15.)
        for m in ALL:
            with self.subTest(m=m):
                model=make(m)
                z=model(self.b)[0][-1]
                self.assertTrue(z[self.b["valid"]].isfinite().all())
                torch.testing.assert_close(z.gather(1,ix),model(alt)[0][-1],atol=1e-5,rtol=1e-5)


if __name__=="__main__":
    unittest.main()
