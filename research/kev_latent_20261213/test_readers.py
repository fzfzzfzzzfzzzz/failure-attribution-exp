"""Small CPU invariants for cached latent readers, no feature artifacts needed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import augment, view
from model import Block, Config, aligned_kl, create, nll
from train_latent import ARMS


class Readers(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        mask = torch.tensor([[True]*5, [True]*3+[False]*2])
        self.batch = dict(steps=torch.randn(2,5,2560), options=torch.randn(2,5,2560),
                          decision=torch.randn(2,2560), pointer_q=torch.randn(2,256),
                          mask=mask, valid=mask, ix=torch.arange(5).expand(2,-1),
                          base=torch.randn(2,5).masked_fill(~mask, -torch.inf))

    def test_augment_preserves_all_gold_and_chronology(self):
        gold = torch.tensor([[0,1,1,0,1], [1,1,1,0,0]], dtype=torch.bool)
        for _ in range(20):
            b = augment(self.batch, gold)
            self.assertIs(b["steps"], self.batch["steps"])
            self.assertEqual(b["valid"].sum(1).tolist(), [4,3])
            self.assertEqual((gold.gather(1,b["ix"]) & b["valid"]).sum(1).tolist(), [3,3])

    def test_marginal_loss_and_renormalization(self):
        x = torch.tensor([[1.,2.,3.,4.]]).log().requires_grad_()
        gold = torch.tensor([[True,False,True,False]])
        torch.testing.assert_close(nll(x,gold), -torch.tensor(.4).log())
        ix, valid = torch.tensor([[2,0,1]]), torch.tensor([[True,True,False]])
        y = x.gather(1,ix).masked_fill(~valid,-torch.inf) + 2.
        kl = aligned_kl(x,y,ix,valid)
        self.assertAlmostEqual(float(kl),0., places=6)
        changed = aligned_kl(x,y+torch.tensor([[0.,1.,0.]]),ix,valid)
        self.assertGreater(float(changed),0.)
        changed.backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertEqual(x.grad[0,3], 0.)

    @torch.no_grad()
    def test_padding_and_permutation(self):
        b = self.batch
        valid = b["valid"]
        ix = torch.tensor([[2,4,1,3,0], [2,1,0,3,4]])
        alt = view(b, ix, valid)
        alt["steps"] = b["steps"].masked_fill(~valid[...,None], 74.)
        alt["options"] = b["options"].masked_fill(~valid[...,None], -55.)
        for name, cfg in ARMS.items():
            with self.subTest(model=name):
                net = create(cfg).eval()
                a = net(b)[0]
                c = net(alt)[0]
                self.assertEqual(len(a), cfg.rounds + 1)
                for x,y in zip(a,c):
                    torch.testing.assert_close(x.gather(1,ix), y, rtol=1e-5, atol=1e-5)
                    self.assertTrue(y[~valid].isneginf().all())

    @torch.no_grad()
    def test_independent_deletion(self):
        b = self.batch
        ix = torch.tensor([[0,2,3,4], [1,2,0,0]])
        mask = torch.tensor([[True]*4, [True,True,False,False]])
        net = create(Config("B",4)).eval()
        reduced = net(view(b,ix,mask))[0][-1]
        torch.testing.assert_close(net(b)[0][-1].gather(1,ix)[mask], reduced[mask])

    @torch.no_grad()
    def test_packed_early_exit_equals_dense_freeze(self):
        b = self.batch
        b["base"] = torch.tensor([[2.,2.,-8.,-7.,-8.],[8.,0.,0.,-torch.inf,-torch.inf]])
        original = Block.forward
        def dense(module, z, memory, visible, valid=None, active=None):
            return original(module, z, memory, visible, valid, None)
        for route in ("B", "C", "D"):
            with self.subTest(route=route):
                net = create(Config(route, 4)).eval()
                net.key_delta[-1].weight.mul_(.1)
                scores, _, active = net(b, adaptive=True)
                self.assertEqual(active[1].tolist(), [2,0])
                for z in scores[2:]:
                    torch.testing.assert_close(z[1], scores[1][1])
                    torch.testing.assert_close(z[0,2:], scores[1][0,2:])
                with patch.object(Block, "forward", dense):
                    reference = net(b, adaptive=True)[0]
                for x, y in zip(scores, reference):
                    torch.testing.assert_close(x,y)

    def test_parameter_sharing(self):
        for name,n in (("loop",1), ("untied",2), ("A4_r8",1), ("D",1)):
            self.assertEqual(len(create(ARMS[name]).blocks), n)


if __name__ == "__main__":
    unittest.main()
