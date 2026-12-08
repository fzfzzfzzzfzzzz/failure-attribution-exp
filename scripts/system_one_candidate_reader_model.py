"""Matched shared-query and candidate-query evidence readers on one frozen KEV encoding."""
from dataclasses import dataclass
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ReaderSpec:
    input_width: int = 2560
    width: int = 64
    heads: int = 4


class CandidateReader(nn.Module):
    def __init__(self, branch, spec=ReaderSpec()):
        super().__init__()
        if branch not in ("shared", "candidate") or spec.width % spec.heads:
            raise ValueError("Invalid reader configuration")
        self.branch = branch
        self.spec = spec
        self.query = nn.Linear(spec.input_width, spec.width, bias=False)
        self.key = nn.Linear(spec.input_width, spec.width, bias=False)
        self.value = nn.Linear(spec.input_width, spec.width, bias=False)
        self.candidate_projection = nn.Linear(spec.input_width, spec.width, bias=False)

    def _normalize(self, hidden):
        return F.rms_norm(hidden.float(), (self.spec.input_width,), eps=1e-6)

    def _heads(self, x):
        b, n, width = x.shape
        return x.reshape(b, n, self.spec.heads, width // self.spec.heads).transpose(1, 2)

    def contexts(self, decision, candidates, memory, memory_mask):
        """Return the actual aggregated vectors [B,Q,64] and their attention weights [B,4,Q,M]."""
        source = decision.unsqueeze(1) if self.branch == "shared" else candidates
        query = self._heads(self.query(self._normalize(source)))
        memory = self._normalize(memory)
        key = self._heads(self.key(memory))
        value = self._heads(self.value(memory))
        scale = math.sqrt(query.shape[-1])
        weights = (query @ key.transpose(-2, -1) / scale).masked_fill(~memory_mask[:, None, None], -torch.inf).softmax(-1)
        context = (weights @ value).transpose(1, 2).flatten(2)
        return context, weights

    def _allocate(self, context, candidate_mask, allocation):
        if allocation not in ("own", "mean", "cycle"):
            raise ValueError(f"Unknown context allocation {allocation}")
        if context.shape[1] == 1 or allocation == "own":
            return context
        if context.shape[:2] != candidate_mask.shape:
            raise ValueError("Candidate context and mask shape differ")
        if allocation == "mean":
            valid = candidate_mask.unsqueeze(-1)
            return context.masked_fill(~valid, 0).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
        # Each valid candidate receives the preceding valid candidate's context, wrapping at the start.
        ordinal = candidate_mask.long().cumsum(1) - 1
        previous = (ordinal - 1).remainder(candidate_mask.sum(1, keepdim=True))
        positions = torch.arange(context.shape[1], device=context.device).expand_as(candidate_mask)
        valid_positions = positions.masked_fill(~candidate_mask, context.shape[1]).sort(1).values
        source = valid_positions.gather(1, previous)
        return context.gather(1, source.unsqueeze(-1).expand_as(context))

    def residual(self, candidates, candidate_mask, context, allocation="own"):
        context = self._allocate(context, candidate_mask, allocation)
        projected = self.candidate_projection(self._normalize(candidates))
        return ((projected * context).sum(-1) / math.sqrt(self.spec.width)).masked_fill(~candidate_mask, 0)

    def read(self, candidates, candidate_mask, native_logits, context, allocation="own"):
        return native_logits.float() + self.residual(candidates, candidate_mask, context, allocation)

    def components(self, decision, candidates, memory, candidate_mask, memory_mask):
        context, weights = self.contexts(decision, candidates, memory, memory_mask)
        return self.residual(candidates, candidate_mask, context), weights, context

    def forward(self, decision, candidates, memory, candidate_mask, memory_mask, native_logits, enabled=True):
        if not enabled:
            return native_logits.float()
        context, _ = self.contexts(decision, candidates, memory, memory_mask)
        return self.read(candidates, candidate_mask, native_logits, context)


def load_deployment(checkpoint, device):
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model = CandidateReader(saved["branch"], ReaderSpec(**saved["spec"]))
    model.load_state_dict(saved["weights"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
