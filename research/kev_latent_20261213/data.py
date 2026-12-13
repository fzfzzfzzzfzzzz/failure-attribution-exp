"""Verified frozen KEV features. The model receives tensors only, never labels or IDs."""
from functools import lru_cache
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / "loop_isolation_20261213"
sys.path.insert(0, str(SOURCE))
import features
from readout import Pointer

sha = features.sha
DATA = SOURCE / "frozen"
D = ROOT / "results/pruning_abcd_20261213/D"


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    raw = (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if p.exists() and p.read_bytes() == raw:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        f.write(raw)


def labels(split):
    if split == "ww":
        path = D / "labels.jsonl"
        assert sha(path) == read(D / "freeze.json")["labels_sha256"]
        ys = features.lines(path)
        for y in ys:
            y.update(gold=[y["gold"]], strict_gold=[y["gold"]], benchmark="Who&When",
                     framework=y["qid"][3:-5], truncated=False)
    else:
        path = SOURCE / "pro" / split / "labels.jsonl"
        assert sha(path) == read(SOURCE / "pro/manifest.json")["partitions"][split]["labels_sha256"]
        ys = features.lines(path)
    assert len(ys) == len({y["qid"] for y in ys}) == read(DATA/"protocol.json")["counts"][split]
    return {y["qid"]: y for y in ys}


@lru_cache(maxsize=2)
def records(final):
    if not __debug__:
        raise RuntimeError("Do not disable input verification with -O")
    return features.inputs(final=final)


class Bank(features.Bank):
    def __init__(self, split, device, final):
        if split == "train" and not final:
            raise ValueError("Training requires complete frozen shards")
        super().__init__(records(final), split, "cpu")
        assert self.n == read(DATA / "protocol.json")["counts"][split]
        w = int(max(self.k))
        b = torch.full((self.n, w), -torch.inf)
        for j, r in enumerate(self.rows):
            b[j, :self.k[j]] = torch.tensor(r["logits"]["tree"])
        with torch.no_grad():
            ptr = Pointer()
            self.q = ptr.q(self.x[:, -2])
            zz = (ptr.k(self.x[:, w:2*w]) * self.q[:, None]).sum(-1) / 16.
            self.parity = dict(max_delta=float((zz-b)[self.valid].abs().max()),
                               matched=int((zz.masked_fill(~self.valid, -torch.inf).argmax(1)
                                            == b.argmax(1)).sum()), n=self.n)
            assert self.parity["max_delta"] < .10 and self.parity["matched"] >= self.n-2
        self.device = device
        self.x, self.q, self.valid, self.base = (a.to(device) for a in (self.x, self.q, self.valid, b))
        if self.gold is not None:
            self.gold = self.gold.to(device)

    def batch(self, ii):
        n = int(max(self.k[ii]))
        w = self.valid.size(1)
        i = torch.as_tensor(ii, dtype=torch.long, device=self.device)
        mask = self.valid[:, :n].index_select(0, i)
        return dict(steps=self.x[:, :n].index_select(0, i),
                    options=self.x[:, w:w+n].index_select(0, i),
                    decision=self.x[:, -2].index_select(0, i), mask=mask,
                    pointer_q=self.q.index_select(0, i), valid=mask,
                    base=self.base[:, :n].index_select(0, i),
                    ix=torch.arange(n, device=self.device).expand(len(ii), -1))

    def batches(self, size, rng=None):
        ii = np.arange(self.n) if rng is None else np.argsort(self.k + rng.uniform(0, 4, self.n))
        batches = [ii[j:j+size] for j in range(0, self.n, size)]
        if rng is not None:
            rng.shuffle(batches)
        for indices in batches:
            yield indices, self.batch(indices)


def load_bank(split, device, final=True):
    return Bank(split, device, final)


def view(b, ix, valid):
    return dict(b, ix=ix, valid=valid,
                base=b["base"].gather(1, ix).masked_fill(~valid, -torch.inf))


def augment(b, gold):
    keep = b["valid"].clone()
    wrong = keep & ~gold
    drop = torch.rand_like(b["base"]).masked_fill(~wrong, -1).argmax(1, keepdim=True)
    keep.scatter_(1, drop, ~wrong.any(1, keepdim=True))
    ix = torch.rand_like(b["base"]).masked_fill(~keep, 2.).argsort(1)
    return view(b, ix, keep.gather(1, ix))


def evaluation_views(bank, ii, b, ys):
    """Independent, deterministic reshuffle and deletion shared across methods."""
    keep = b["mask"].cpu().numpy().copy()
    order = b["ix"].cpu().numpy().copy()
    delete = order.copy()
    for j, i in enumerate(ii):
        row = bank.rows[i]
        qid, ids = row["qid"], row["order"]
        n = len(ids)
        rng = np.random.default_rng(int(hashlib.sha256(("kev-13/"+qid).encode()).hexdigest()[:16], 16))
        perm = rng.permutation(n)
        if np.array_equal(perm, np.arange(n)):
            perm = np.roll(perm, 1)
        order[j, :n] = perm
        target = set(ys[qid]["gold"])
        assert target and target <= set(ids)
        wrong = [a for a, key in enumerate(ids) if key not in target]
        if wrong:
            drop = rng.choice(wrong)
            delete[j, :n-1] = np.delete(np.arange(n), drop)
            keep[j, n-1] = False
    def tensor(a):
        return torch.from_numpy(a).to(bank.device)
    return view(b, tensor(order), b["mask"]), view(b, tensor(delete), tensor(keep))
