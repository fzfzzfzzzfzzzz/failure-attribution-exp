"""Equal-cost, label-free menu assignment with nested subsets for native AQuA runs."""
from hashlib import sha256
from itertools import permutations


IDS = tuple("ABCDE")
# A cycle of rotations visits every physical position once. Exclude any cycle
# containing the canonical menu so that all five reorders are extra calls.
REORDER_CYCLES = tuple(p for p in permutations(IDS[1:]) if p != IDS[1:])
SEED = "KEV-AQuA-matched-depth-v1"


def digest(*fields):
    return sha256("\x1f".join((SEED,*fields)).encode()).digest()


def menus(dataset, qid):
    ring = sorted(IDS, key=lambda a:digest(dataset,qid,"deletion",a))
    index = int.from_bytes(digest(dataset,qid,"reorder"), "big") % len(REORDER_CYCLES)
    cycle = ["A", *REORDER_CYCLES[index]]
    subsets = {}
    for name,size in (("single",4),("double",3),("pair",2)):
        subsets[name] = [sorted((ring+ring)[t:t+size]) for t in range(5)]
    return {"original":list(IDS), "reorder":[cycle[t:]+cycle[:t] for t in range(5)], **subsets}
