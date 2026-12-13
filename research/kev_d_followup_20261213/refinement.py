"""Controlled D variants. No changes to the frozen encoder, Pointer or previous run."""
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "kev_latent_20261213"
sys.path.insert(0, str(PREV))
from model import Reader, Config, gather

CORE = ("D","fixed","none","rival","rival_fixed","one")
EXTRA = ("scalar","summary","uniform","detach","reset","change","option")
ALL = CORE + EXTRA


def rival_difference(logits, cand, valid):
    """Exact leave-one-out softmax, robust even if the winner has p == 1."""
    k = logits.size(1)
    allowed = valid[:,None,:] & ~torch.eye(k, dtype=torch.bool, device=logits.device)[None]
    # No competing candidate on singleton menus. Never softmax an all-masked row.
    z = logits[:,None,:].masked_fill(~allowed, torch.finfo(logits.dtype).min)
    p = z.softmax(-1).masked_fill(~allowed, 0.)
    return (cand - p @ cand) * allowed.any(-1,keepdim=True)


class Refine(Reader):
    def __init__(self, name):
        if name not in ALL:
            raise ValueError(name)
        super().__init__(Config("D", rounds=1 if name == "one" else 2))
        self.name = name
        # Instantiate in identical order and retain the same initialization for common layers.
        if name in ("none","scalar"):
            self.compare.requires_grad_(False)
        if name in ("none","summary"):
            self.prob.requires_grad_(False)

    def forward(self, batch, adaptive=False, trace=False):
        if adaptive:
            raise ValueError("Only fixed-depth D is under test")
        name = self.name
        base, valid, ix = batch["base"], batch["valid"], batch["ix"]
        h, opt = self.project(batch["steps"]), self.project(batch["options"])
        q = self.project(batch["decision"])[:,None,:]
        cand = gather(opt if name == "option" else opt + h, ix)
        memory = torch.cat((h, cand), dim=1)
        visible = torch.cat((batch["mask"], valid), dim=1)[:,None,:]
        z0 = z = cand + q
        outputs, states = [base], []
        for t in range(self.cfg.rounds):
            x = z0 if name == "reset" else z
            if name != "none":
                prev = base if name in ("fixed","rival_fixed") else outputs[-1]
                if name == "uniform":
                    prev = torch.zeros_like(base).masked_fill(~valid,-torch.inf)
                if name == "detach":
                    prev = prev.detach()
                p = prev.softmax(-1)[...,None]
                if name == "change" and t:
                    p = p - base.softmax(-1)[...,None]
                if name != "summary":
                    x = x + self.prob(p)
                if name != "scalar":
                    if name in ("rival","rival_fixed"):
                        evidence = rival_difference(prev,cand,valid)
                    else:
                        evidence = (p*cand).sum(1,keepdim=True)
                    x = x + self.compare(evidence)
            z = self.blocks[0](x, memory, visible)
            delta = (self.key_delta(z) * batch["pointer_q"][:,None]).sum(-1)/16.
            outputs.append((base + delta).masked_fill(~valid, -torch.inf))
            if trace:
                states.append(z)
        return outputs, states, []


def make(name):
    return Refine(name)
