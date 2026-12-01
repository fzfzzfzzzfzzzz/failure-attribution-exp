"""Frozen Kev-4B with aligned, isolated option branches and a shared decision token.

Full-attention layers read all retained branches. In Qwen3.5's recurrent layers,
each branch advances its native convolution and DeltaNet state with the shared
decision input. Their mixer outputs are averaged before the residual and MLP.
Independent branch prefills can be reused across permutations and deletions.
"""
from collections import defaultdict
from dataclasses import dataclass

import torch

from kev.api import SystemOneRequest, to_record
from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, encode
from kev_mcq_deletion_run import INSTRUCTION


@dataclass
class Prepared:
    labels: tuple
    prefix_length: int
    token_ranges: list
    decide_id: int
    hidden_options: torch.Tensor
    layer_banks: list


class BranchState:
    """Temporary one-token read of the indicated branch states in one linear layer."""
    def __init__(self, conv, recurrent):
        self.conv = conv
        self.recurrent = recurrent

    def get_conv_state(self, layer_idx, state_idx):
        return self.conv

    def get_recurrent_state(self, layer_idx, state_idx):
        return self.recurrent

    def is_recording_past(self, layer_idx):
        return False

    def update_recurrent_state(self, new_state, layer_idx):
        pass  # There is no subsequent decision token.


class MenuKV:
    """Gather the shared prefix once and each retained option in its supplied order."""
    def __init__(self, past_keys, past_values):
        self.past_keys = past_keys
        self.past_values = past_values

    def update(self, keys, values, layer_idx):
        return torch.cat((self.past_keys, keys), dim=2), torch.cat((self.past_values, values), dim=2)


class TreeScorer:
    def __init__(self, tok, model):
        if not model.hybrid or model.training or model.head.temperature != 1:
            raise ValueError("This scorer requires the frozen, uncalibrated hybrid Kev model in evaluation mode.")
        self.tok = tok
        self.model = model
        self.trunk = model.lm.get_base_model()
        self.device = next(self.trunk.parameters()).device

    @torch.inference_mode()
    def prepare(self, state, menu):
        request = SystemOneRequest(model="kev-4b", state=state, questions={
            "answer": {"type": "choice", "instructions": INSTRUCTION, "criteria": menu}})
        record, metadata = to_record(request)
        enc = encode(self.tok, record, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH,
                     strict=True, option_isolation=True)
        labels = tuple(metadata[0]["keys"])
        assert labels == tuple(menu) and len(enc["decide_idx"]) == 1
        tags = enc["opt"]
        prefix_length = tags.index(0)
        spans = []
        token_ranges = []
        start = prefix_length
        for i, end in enumerate(enc["opt_idx"][0]):
            span = enc["ids"][start:end + 1]
            assert tags[start:end + 1] == [i] * len(span)
            assert enc["pos"][start:end + 1] == list(range(prefix_length, prefix_length + len(span)))
            spans.append(span)
            token_ranges.append(range(start, end + 1))
            start = end + 1
        assert enc["decide_idx"] == [start] and start + 1 == len(tags)
        prefix = enc["ids"][:prefix_length]
        def forward(ids):
            input_ids = torch.tensor([ids], device=self.device)
            return self.model.lm(input_ids=input_ids, use_cache=True)

        # Use a prefix-only forward for a prefix bank independent of any option.
        prefix_cache = forward(prefix).past_key_values
        caches, hidden = [], []
        for span in spans:
            output = forward(prefix + span)
            caches.append(output.past_key_values)
            hidden.append(output.last_hidden_state[0, -1].float().clone())
        layer_banks = []
        for i, layer in enumerate(self.trunk.layers):
            if layer.block_type == "linear_attention":
                conv = torch.cat([c.get_conv_state(i, state_idx=0) for c in caches])
                recurrent = torch.cat([c.get_recurrent_state(i, state_idx=0) for c in caches])
                layer_banks.append((conv, recurrent))
            elif layer.block_type == "full_attention":
                bank = []
                for name in ("keys", "values"):
                    parts = [getattr(prefix_cache.layers[i], name)]
                    parts.extend(getattr(c.layers[i], name)[:, :, prefix_length:] for c in caches)
                    bank.append(torch.cat(parts, dim=2))
                layer_banks.append(tuple(bank))
            else:
                raise ValueError(f"Unknown Qwen3.5 layer type {layer.block_type}")
        return Prepared(labels, prefix_length, token_ranges, enc["ids"][start], torch.stack(hidden), layer_banks)

    @torch.inference_mode()
    def evaluate(self, prepared, menus, diagnostics=False):
        """Actually execute every requested menu, preserving the caller's physical branch order."""
        results = [None] * len(menus)
        groups = defaultdict(list)
        for i, labels in enumerate(menus):
            indices = [prepared.labels.index(k) for k in labels]
            if not indices or len(set(indices)) != len(indices):
                raise ValueError("A menu must contain one or more distinct options.")
            token_count = sum(len(prepared.token_ranges[j]) for j in indices)
            groups[len(indices), token_count].append((i, indices))
        for group in groups.values():
            entries = self._read(prepared, [indices for _, indices in group], diagnostics)
            for (i, _), entry in zip(group, entries, strict=True):
                results[i] = entry
        return results

    def _read(self, p, menus, diagnostics):
        batch_size = len(menus)
        n_branches = len(menus[0])
        branch_ids = torch.tensor(menus, device=self.device)
        flat_ids = branch_ids.flatten()
        visible_rows = []
        decision_positions = []
        for row in menus:
            visible = list(range(p.prefix_length))
            for j in row:
                visible.extend(p.token_ranges[j])
            visible_rows.append(visible)
            decision_positions.append(p.prefix_length + max(len(p.token_ranges[j]) for j in row))
        token_ids = torch.tensor(visible_rows, device=self.device)
        pos = torch.tensor(decision_positions, device=self.device).view(1, batch_size, 1).expand(3, -1, -1)
        decide = torch.full((batch_size, 1), p.decide_id, device=self.device, dtype=torch.long)
        h = self.trunk.embed_tokens(decide)
        rope = self.trunk.rotary_emb(h, pos)
        # A one-query row sees all gathered K/V including the decision token itself.
        mask = torch.zeros((batch_size, 1, 1, token_ids.shape[1] + 1), device=self.device, dtype=h.dtype)
        for layer, (a, b) in zip(self.trunk.layers, p.layer_banks, strict=True):
            normalized = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                # a,b: [1, heads, all_tokens, dim]. One index row selects one menu.
                def gather(bank):
                    return bank[0].index_select(1, token_ids.flatten()).reshape(
                        bank.shape[1], batch_size, token_ids.shape[1], bank.shape[-1]).transpose(0, 1)
                mixed, _ = layer.self_attn(hidden_states=normalized, position_embeddings=rope,
                                           attention_mask=mask, past_key_values=MenuKV(gather(a), gather(b)))
            else:
                branch_input = normalized.repeat_interleave(n_branches, dim=0)
                # The native one-token convolution mutates its cache. index_select
                # creates scratch rows so no evaluated menu can alter another.
                states = BranchState(a.index_select(0, flat_ids), b.index_select(0, flat_ids))
                mixed = layer.linear_attn(hidden_states=branch_input, cache_params=states, attention_mask=None)
                mixed = mixed.reshape(batch_size, n_branches, 1, h.shape[-1]).mean(dim=1)
            h = h + mixed
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.trunk.norm(h)[:, 0].float()
        out = []
        for i, indices in enumerate(menus):
            labels = [p.labels[j] for j in indices]
            candidates = p.hidden_options.index_select(0, branch_ids[i])
            logits = self.model.head(h[i], candidates)
            n_tokens = token_ids.shape[1] + 1
            score = dict(logits=dict(zip(labels, logits.tolist(), strict=True)), n_tokens=n_tokens,
                         input_tokens=n_tokens)
            if diagnostics:
                score["q"] = self.model.head.q(h[i]).tolist()
                score["k"] = dict(zip(labels, self.model.head.k(candidates).tolist(), strict=True))
            out.append(score)
        return out
