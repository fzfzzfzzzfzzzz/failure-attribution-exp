"""Non-generative readers. All trainable computation starts after the KEV cache."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from system_one_d123_model import RecoveryHead, Spec


@dataclass(frozen=True)
class Config:
    route: str
    rounds: int = 2
    width: int = 32
    tied: bool = True
    slots: int = 4
    interact: bool = True
    partition: bool = False
    state: str = "local"
    every: int = 1
    share_global: bool = False
    aggregate: bool = False
    feedback: str = "full"
    update: str = "plain"
    accumulate: bool = False
    aux: float = 0.
    consistency: float = 0.


def gather(x, ix):
    return x.gather(1, ix[..., None].expand(-1, -1, x.size(-1)))


def masked_mean(x, valid):
    return (x * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]


class Block(nn.Module):
    """Pre-norm self/cross attention with a static memory and a two-layer FFN."""
    def __init__(self, d, interact, update):
        super().__init__()
        self.update = update
        if interact:
            self.self_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d))
            self.self_out = nn.Linear(d, d)
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.kv = nn.Linear(d, 2*d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
        if update == "gate":
            self.gate = nn.Linear(d, d)

    @staticmethod
    def attend(q, k, v, mask):
        q, k, v = [t.unflatten(-1, (4, -1)).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        return y.transpose(1, 2).flatten(-2)

    def forward(self, z, memory, visible, valid=None, active=None):
        # Hard stopping is inference-only. Pack live queries before projections/FFN.
        k, v = self.kv(memory).chunk(2, -1)
        if active is not None:
            batch, col = active.nonzero(as_tuple=True)
            old = z
            z = z[batch, col][:, None, :]
            k, v, visible = k[batch], v[batch], visible[batch]
        start = z
        if hasattr(self, "self_qkv"):
            q1, k1, v1 = self.self_qkv(z).chunk(3, -1)
            z = z + self.self_out(self.attend(q1, k1, v1, valid[:, None, :]))
        z = z + self.out(self.attend(self.query(z), k, v, visible))
        proposal = z + self.ff(z)
        delta = proposal - start
        if self.update == "residual":
            proposal = start + .5 * delta
        elif self.update == "gate":
            proposal = start + self.gate(start).sigmoid() * delta
        elif self.update == "clip":
            proposal = start + delta / delta.norm(dim=-1, keepdim=True).clamp_min(1.)
        if active is not None:
            result = old.clone()
            result[batch, col] = proposal[:, 0]
            return result
        return proposal


class Legacy(nn.Module):
    """Same D2/D3 implementation. No state classes supervised on real trajectories."""
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.head = RecoveryHead(Spec(width=c.width, iterations=c.rounds, shared=c.tied))
        self.head.aux_head.requires_grad_(False)
        self.head.s_norm.requires_grad_(False)

    def forward(self, batch, adaptive=False, trace=False):
        h = self.head
        base, valid = batch["base"], batch["valid"]
        opts = gather(batch["options"], batch["ix"])
        logits, _, zs = h(batch["steps"], batch["mask"], opts, valid,
                          batch["decision"], base, diagnose=True)
        scores = [base]
        for z in zs[:-1]:
            q = h.read_query(h.q_norm(z.mean(1)))
            k = h.k_norm(h.project(opts))
            delta = (h.read_candidate(k)*q[:, None]).sum(-1)/math.sqrt(self.cfg.width)
            scores.append((base + delta + h.option_bias(k).squeeze(-1)).masked_fill(~valid, -torch.inf))
        return scores + [logits], zs if trace else [], []


class Reader(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        d, route = c.width, c.route
        self.project = nn.Linear(2560, d)
        if route == "A":
            self.seed = nn.Parameter(torch.randn(1, c.slots, d) * .1)
        if route != "flat":
            interaction = route == "loop" or (route == "A" and c.interact)
            self.blocks = nn.ModuleList(Block(d, interaction, c.update)
                                        for _ in range(1 if c.tied else c.rounds))
        if route == "C" and not c.share_global:
            self.global_block = Block(d, False, c.update)
        if route == "D":
            self.prob = nn.Linear(1, d, bias=False)
            self.compare = nn.Linear(d, d, bias=False)
        # Pointer correction q_KEV dot (k_KEV + delta_k) / sqrt(256).
        self.key_delta = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256, bias=False))
        nn.init.normal_(self.key_delta[-1].weight, std=.01)

    def forward(self, batch, adaptive=False, trace=False):
        c = self.cfg
        route = c.route
        base, valid, ix = batch["base"], batch["valid"], batch["ix"]
        mask = batch["mask"]
        h, opt = self.project(batch["steps"]), self.project(batch["options"])
        q = self.project(batch["decision"])[:, None, :]
        cand = gather(opt + h, ix)
        # Message chronology never follows menu permutations or deletions.
        memory = torch.cat((h, cand), dim=1)
        visible = torch.cat((mask, valid), 1)[:, None, :]
        local = cand + q
        g = q
        z = local
        if route == "A":
            z = q + self.seed
            if c.partition:
                ids = torch.arange(c.slots, device=h.device)[None, :, None]
                own = ix[:, None, :] % c.slots == ids
                visible = torch.cat((mask[:, None, :].expand(-1, c.slots, -1),
                                     own & valid[:, None, :]), -1)
        if route == "B":
            if c.state == "global":
                z = q
            elif c.state == "local":
                memory, visible = h, mask[:, None, :]
            else:
                z = torch.cat((q, local), dim=1)
        if adaptive and (self.training or route not in ("B", "C", "D") or c.state != "local"):
            raise ValueError("Adaptive inference requires local candidate states")
        scores, states, active_counts = [base], [], []
        active = valid
        for t in range(c.rounds):
            if adaptive and t:
                # Uncertainty around the runner-up boundary. Conflict keeps both leaders.
                probs = scores[-1].softmax(-1)
                best = probs.topk(2, dim=-1).values
                gap = best[:, :1] - best[:, 1:]
                distance = torch.where(probs == best[:, :1], gap, best[:, :1] - probs)
                cont = torch.sigmoid((.18 - distance) * 16.)
                active = active & (cont >= .5)
                if not active.any():
                    scores.extend([scores[-1]] * (c.rounds - t))
                    active_counts.extend([torch.zeros_like(valid.sum(1))] * (c.rounds - t))
                    break
            packed = active if adaptive and t else None
            if adaptive or trace:
                active_counts.append(active.sum(1))
            if route != "flat":
                block = self.blocks[0 if c.tied else t]
            if route == "A":
                z = block(z, memory, visible, torch.ones_like(z[..., 0], dtype=torch.bool))
                # Each candidate reads a soft mixture of slots.
                mix = (cand @ z.transpose(1, 2) / math.sqrt(c.width)).softmax(-1)
                read = cand + mix @ z
            elif route == "B":
                z = block(z, memory, visible, active=packed)
                if c.state == "both":
                    read = z[:, 1:] + z[:, :1]
                else:
                    read = cand + z if c.state == "global" else z
            elif route == "C":
                proposal = block(z + g, h, mask[:, None, :], active=packed)
                z = torch.where(active[..., None], proposal, z) if adaptive else proposal
                if (t+1) % c.every == 0:
                    gb = block if c.share_global else self.global_block
                    if c.aggregate:
                        summary = masked_mean(z, valid)
                        gm = torch.cat((h, summary), 1)
                        gm_mask = torch.cat((mask, valid[:, :1]), 1)
                    else:
                        gm, gm_mask = torch.cat((h, z), 1), torch.cat((mask, valid), 1)
                    g = gb(g, gm, gm_mask[:, None, :])
                read = z + g
            elif route == "D":
                prev = scores[-1]
                if c.feedback == "top2":
                    cutoff = prev.topk(2, dim=1).values[:, -1:]
                    prev = prev.masked_fill(prev < cutoff, -torch.inf)
                p = prev.softmax(-1)[..., None]
                summary = (p * (z if c.feedback == "joint" else cand)).sum(1, keepdim=True)
                x = z + self.prob(p) + self.compare(summary)
                proposal = block(x, memory, visible, active=packed)
                z = torch.where(active[..., None], proposal, z) if adaptive else proposal
                read = z
            elif route == "loop":
                z = block(z, h, mask[:, None, :], valid)
                read = z
            elif route == "flat":
                read = z
            else:
                raise ValueError(route)
            if trace:
                states.append(z)
            delta = (self.key_delta(read) * batch["pointer_q"][:, None]).sum(-1) / 16.
            logits = scores[-1] + delta / c.rounds if c.accumulate else base + delta
            if adaptive:
                logits = torch.where(active, logits, scores[-1])
            scores.append(logits.masked_fill(~valid, -torch.inf))
        return scores, states, active_counts


def create(c):
    return Legacy(c) if c.route == "legacy" else Reader(c)


def nll(z, gold):
    return (z.logsumexp(1) - z.masked_fill(~gold, -torch.inf).logsumexp(1)).mean()


def aligned_kl(full, altered, ix, valid):
    """Symmetric KL after restriction, alignment by original index and renormalization."""
    a = full.gather(1, ix).masked_fill(~valid, -torch.inf).log_softmax(1)
    b = altered.masked_fill(~valid, -torch.inf).log_softmax(1)
    a, b = a.masked_fill(~valid, 0.), b.masked_fill(~valid, 0.)
    return .5 * ((a.exp()-b.exp())*(a-b)).sum(1).mean()
