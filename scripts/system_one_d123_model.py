"""One frozen KEV encoding followed by a residual pointer with optional shared depth."""
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    width: int = 64
    heads: int = 4
    input_width: int = 2560
    iterations: int = 1
    shared: bool = True
    slots: int = 3
    state_classes: int = 10


class StateUpdate(nn.Module):
    """Pre-norm slot self-attention, cross-attention over static K/V, then FFN."""
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d) for _ in range(3))
        self.self_qkv = nn.Linear(d, d*3)
        self.self_out = nn.Linear(d, d)
        self.memory_q = nn.Linear(d, d)
        self.cross_out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def split_heads(self, x):
        return x.unflatten(-1,(self.heads,-1)).transpose(1,2)

    def merge_heads(self, x):
        return x.transpose(1,2).flatten(-2)

    def forward(self,z,mk,mv,visible):
        q,k,v = (self.split_heads(t) for t in self.self_qkv(self.norm1(z)).chunk(3,-1))
        z = z + self.self_out(self.merge_heads(F.scaled_dot_product_attention(q,k,v)))
        q = self.split_heads(self.memory_q(self.norm2(z)))
        y = F.scaled_dot_product_attention(q,mk,mv,attn_mask=visible[:,None,None,:])
        z = z + self.cross_out(self.merge_heads(y))
        return z + self.ff(self.norm3(z))


class RecoveryHead(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        d = spec.width
        if spec.iterations not in (1,2,4) or spec.slots != 3 or d%spec.heads:
            raise ValueError("Invalid architecture")
        self.project = nn.Linear(spec.input_width,d)
        self.seed_slots = nn.Parameter(torch.empty(1,spec.slots,d))
        nn.init.normal_(self.seed_slots,std=.05)
        self.mem_kv = nn.Linear(d,2*d)
        self.updates = nn.ModuleList(StateUpdate(d,spec.heads) for _ in range(1 if spec.shared else spec.iterations))
        self.q_norm,self.k_norm,self.s_norm = (nn.LayerNorm(d) for _ in range(3))
        self.read_query = nn.Linear(d,d)
        self.read_candidate = nn.Linear(d,d)
        self.option_bias = nn.Linear(d,1)
        self.aux_head = nn.Linear(d,spec.state_classes)
        self.register_buffer("anchor_indices",torch.tensor([1,4,7]))
        self.register_buffer("inv_frequency",10000**(-torch.arange(0,d,2).float()/d))

    def forward(self,memory,memory_mask,options,option_mask,decision,native_logits,
                enabled=True,auxiliary=False,reset_each_round=False,diagnose=False):
        if not enabled:
            return native_logits.float().masked_fill(~option_mask,float("-inf")),None
        # The frozen final-layer features are BF16. All parameters and operations below are FP32.
        mem=self.project(memory.float())
        pos=torch.arange(memory.shape[1],device=mem.device).float()[:,None]*self.inv_frequency[None,:]
        mem=mem+torch.stack((pos.sin(),pos.cos()),-1).flatten(-2)*.1
        # Real task inputs may contain fewer visible spans than the three fixed program anchors.
        end=memory_mask.sum(-1,keepdim=True)-1
        ix=torch.minimum(self.anchor_indices[None,:],end)
        anchors=mem.gather(1,ix[:,:,None].expand(-1,-1,mem.shape[-1]))
        initial=anchors+self.project(decision.float())[:,None,:]+self.seed_slots
        z=initial
        mk,mv=(self.updates[0].split_heads(t) for t in self.mem_kv(mem).chunk(2,-1))
        intermediate=[]
        for i in range(self.spec.iterations):
            update=self.updates[0 if self.spec.shared else i]
            z=update(initial if reset_each_round else z,mk,mv,memory_mask)
            if diagnose:
                intermediate.append(z)
        q=self.read_query(self.q_norm(z.mean(dim=1)))
        opts=self.k_norm(self.project(options.float()))
        delta=(self.read_candidate(opts)*q[:,None,:]).sum(-1)/math.sqrt(self.spec.width)+self.option_bias(opts).squeeze(-1)
        logits=(native_logits.float()+delta).masked_fill(~option_mask,float("-inf"))
        states=self.aux_head(self.s_norm(z)) if auxiliary else None
        if diagnose:
            return logits,states,intermediate
        return logits,states


class Deployment(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,decision,candidates,memory,candidate_mask,memory_mask,native_logits):
        z,_=self.model(memory,memory_mask,candidates,candidate_mask,decision,native_logits)
        return z


def load_deployment(checkpoint,device):
    obj=torch.load(Path(checkpoint),map_location="cpu",weights_only=True)
    model=RecoveryHead(Spec(**obj["spec"]))
    model.load_state_dict(obj["weights"],strict=True)
    return Deployment(model.to(device)).eval()
