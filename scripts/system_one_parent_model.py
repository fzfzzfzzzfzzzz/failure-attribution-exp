"""Residual KEV readout with a manipulable predicted parent-digit probability vector."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from system_one_d123_model import StateUpdate


@dataclass(frozen=True)
class ParentSpec:
    input_width: int = 2560
    width: int = 64
    heads: int = 4
    digits: int = 10


class ParentReadout(nn.Module):
    """All lines use the same state decoder. Only the public parent index selects a row."""
    def __init__(self,spec=ParentSpec()):
        super().__init__()
        self.spec=spec
        d=spec.width
        self.project=nn.Linear(spec.input_width,d)
        self.mem_kv=nn.Linear(d,2*d)
        self.update=StateUpdate(d,spec.heads)
        self.state_norm=nn.LayerNorm(d)
        self.state_decoder=nn.Linear(d,spec.digits)
        self.option_norm=nn.LayerNorm(d)
        self.context_norm=nn.LayerNorm(d)
        self.direct_query=nn.Linear(d,d)
        self.direct_option=nn.Linear(d,d)
        self.direct_bias=nn.Linear(d,1)
        self.channel_context=nn.Linear(d,d)
        self.channel_option=nn.Linear(d,d)
        self.digit_compatibility=nn.Linear(d,spec.digits)
        self.register_buffer("inv_frequency",10000**(-torch.arange(0,d,2).float()/d))

    def encode(self,memory,memory_mask,options,option_mask,decision,native_logits,parent_index):
        """Compute context and channel coefficients once, independently of interventions."""
        mem=self.project(memory.float())
        phase=torch.arange(mem.size(1),device=mem.device)[:,None]*self.inv_frequency[None,:]
        mem=mem+.1*torch.stack((phase.sin(),phase.cos()),dim=-1).flatten(-2)
        decision=self.project(decision.float())
        mk,mv=(self.update.split_heads(x) for x in self.mem_kv(mem).chunk(2,dim=-1))
        # Nine public statement positions on the register benchmark, fixed across train and dev.
        # All update attention queries see the whole public program, including later statements.
        states=self.update(mem+decision[:,None,:],mk,mv,memory_mask)
        state_logits=self.state_decoder(self.state_norm(states))
        batch=torch.arange(mem.size(0),device=mem.device)
        parent=state_logits[batch,parent_index].softmax(dim=-1)
        opts=self.option_norm(self.project(options.float()))
        count=memory_mask.sum(dim=1)
        avg=(states*memory_mask[:,:,None]).sum(1)/count[:,None]
        context=self.context_norm(avg+decision)
        direct_delta=(self.direct_option(opts)*self.direct_query(context)[:,None,:]).sum(-1)/math.sqrt(self.spec.width)
        direct=(native_logits.float()+direct_delta+self.direct_bias(opts).squeeze(-1)).masked_fill(~option_mask,float("-inf"))
        # The final operation's hidden state can condition how an estimated digit supports each option.
        # No symbolic arithmetic or supervised state labels are part of these coefficients.
        tail=self.context_norm(states[batch,count-1]+decision)
        joint=torch.tanh(self.channel_option(opts)+self.channel_context(tail)[:,None,:])
        digit_scores=self.digit_compatibility(joint)
        return direct,digit_scores,parent,state_logits

    def read(self,direct,digit_scores,probability):
        return direct+(digit_scores*(probability-1/self.spec.digits)[:,None,:]).sum(-1)

    def forward(self,memory,memory_mask,options,option_mask,decision,native_logits,parent_index):
        direct,coeff,parent,state_logits=self.encode(memory,memory_mask,options,option_mask,decision,native_logits,parent_index)
        return self.read(direct,coeff,parent),state_logits,parent


def load_deployment(path,device):
    blob=torch.load(path,map_location="cpu",weights_only=True)
    model=ParentReadout(ParentSpec(**blob["spec"]))
    model.load_state_dict(blob["weights"],strict=True)
    return model.to(device).eval()
