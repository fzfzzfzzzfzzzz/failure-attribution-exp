"""Answer-blind directed pair features for the frozen choice-response menus.

A pair is oriented from i to rival j. A positive margin or net flip favors i.
Only the fixed prefix of full permutations supplies F and the matched M scores.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np


ORDER_COLUMNS = ("pair_win_rate", "mean_pair_margin")
SUBMENU_COLUMNS = (
    "co_pair_win_rate", "co_mean_pair_margin", "co_i_top1_rate",
    "drop_j_i_top1_rate", "drop_direction_difference", "drop_handoff_j_to_i_rate",
)


def score_map(probe):
    ids, logits = probe["order"], probe["logits"]
    if len(ids) < 2 or len(ids) != len(set(ids)):
        raise ValueError("Need at least two unique candidate IDs")
    scores = {c:float(x) for c, x in zip(ids, logits, strict=True)}
    if not all(map(isfinite, scores.values())):
        raise ValueError("Nonfinite logit")
    return scores


def top(scores):
    return min(scores, key=lambda c: (-scores[c], c))


def mean(values):
    return sum(values)/len(values) if values else np.nan


def pair_win(margin):
    return 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)


@dataclass
class Matched:
    mask: dict
    real: dict
    mask_winner: str
    real_winner: str
    full_winner: str


def prepare(pool, full, deleted, base_full):
    if not 1 <= index(base_full) <= len(full) or list(full[0]["order"]) != list(pool):
        raise ValueError("Invalid full-menu prefix or original semantic order")
    candidates = set(pool)
    if len(candidates) != len(pool) or not all(isinstance(c,str) for c in pool):
        raise ValueError("The complete pool needs unique string IDs")
    permutations = [score_map(p) for p in full[:base_full]]
    if any(set(p) != candidates for p in permutations):
        raise ValueError("Full permutation changed the candidate set")
    by_size = defaultdict(list)
    single_drops = defaultdict(list)
    for probe in deleted:
        parent_idx = index(probe["parent"])
        if not 0 <= parent_idx < base_full:
            raise ValueError("The deletion parent is outside the frozen full-menu prefix")
        parent = permutations[parent_idx]
        real = score_map(probe)
        if not set(real) < candidates or [c for c in parent if c in real] != list(real):
            raise ValueError("The deletion is not a proper order-preserving subsequence of its parent")
        # Renormalization adds a common log offset; pairwise differences and
        # winners in M can therefore be read from the restricted raw logits.
        mask = {c:parent[c] for c in real}
        obs = Matched(mask, real, top(mask), top(real), top(parent))
        by_size[len(real)].append(obs)
        removed = candidates - real.keys()
        if len(removed) == 1:
            single_drops[next(iter(removed))].append(obs)
    return permutations, by_size, single_drops


def singleton_stats(dropped, survivor, single_drops):
    probes = single_drops.get(dropped, ())
    handoffs = [r for r in probes if r.full_winner == dropped]
    out = {"n":len(probes), "eligible_handoffs":len(handoffs)}
    for mode in ("mask", "real"):
        wins = sum(getattr(r,mode+"_winner") == survivor for r in probes)
        successors = sum(getattr(r,mode+"_winner") == survivor for r in handoffs)
        out[mode] = dict(wins=wins, win_rate=wins/len(probes) if probes else np.nan,
                         handoffs=successors, handoff_rate=successors/len(handoffs) if handoffs else np.nan)
    return out


def observed_pair(i, j, by_size):
    """Count observations at each k first, then average the observed k strata equally."""
    strata = {}
    for k, probes in by_size.items():
        common = [r for r in probes if i in r.real and j in r.real]
        cell = {"n":len(common)}
        margins = {}
        for mode in ("mask", "real"):
            gap = [getattr(r,mode)[i] - getattr(r,mode)[j] for r in common]
            margins[mode] = gap
            cell[mode+"_pair_win_rate"] = mean([pair_win(v) for v in gap])
            cell[mode+"_mean_pair_margin"] = mean(gap)
            cell[mode+"_i_top1_rate"] = mean([getattr(r,mode+"_winner") == i for r in common])
        gaps = list(zip(margins["mask"], margins["real"], strict=True))
        cell["mean_log_odds_change"] = mean([d-m for m,d in gaps])
        cell["flips_to_i"] = sum(m < 0 and d > 0 for m,d in gaps)
        cell["flips_to_j"] = sum(m > 0 and d < 0 for m,d in gaps)
        cell["net_pair_flip_rate"] = (cell["flips_to_i"]-cell["flips_to_j"])/len(gaps) if gaps else np.nan
        # Separate strict flips from movements to/from exact ties (half a win).
        cell["pair_win_share_change"] = mean([pair_win(d)-pair_win(m) for m,d in gaps])
        strata[k] = cell
    return strata


def pair_features(pool, full, deleted, base_full):
    """Return candidate-aligned feature blocks and all directed audit edges.

    The rival of each candidate is the other candidate with greatest original
    F logit, with lexical-ID ties. Neither a candidate's ID nor counts enter
    the blocks. Coverage and both directions of every handoff remain in edges.
    Within each k, an absent candidate does not count as a loser. The collapse
    averages only k with positive copresence; no observations yields NaN.
    """
    permutations, by_size, single_drops = prepare(pool, full, deleted, base_full)
    base = permutations[0]
    blocks = {
        name:{c:np.full(len(pool), np.nan) for c in columns}
        for name, columns in (("order_pair",ORDER_COLUMNS),("mask_pair",SUBMENU_COLUMNS),("real_pair",SUBMENU_COLUMNS))
    }
    edges = []
    drop_stats = {(a,b):singleton_stats(a,b,single_drops) for a in pool for b in pool if a != b}
    for idx, i in enumerate(pool):
        rival = min((c for c in pool if c != i), key=lambda c: (-base[c], c))
        for j in pool:
            if i == j:
                continue
            gaps = [r[i]-r[j] for r in permutations]
            order = dict(pair_win_rate=mean([pair_win(x) for x in gaps]), mean_pair_margin=mean(gaps))
            strata = observed_pair(i, j, by_size)
            observed = [s for s in strata.values() if s["n"]]
            def across(key):
                return mean([s[key] for s in observed])
            forward, reverse = drop_stats[j,i], drop_stats[i,j]
            edge = dict(i=i, j=j, primary_opponent=j==rival, original_pair_margin=gaps[0], n_full=len(gaps),
                        full_i_top1_rate=mean([top(r)==i for r in permutations]),
                        n_copresent=sum(s["n"] for s in observed), n_observed_sizes=len(observed),
                        by_size=strata, drop_j_i=forward, drop_i_j=reverse,
                        mean_log_odds_change=across("mean_log_odds_change"),
                        net_pair_flip_rate=across("net_pair_flip_rate"),
                        pair_win_share_change=across("pair_win_share_change"))
            edge["order_pair"] = order
            for mode in ("mask", "real"):
                f, r = forward[mode], reverse[mode]
                edge[mode+"_pair"] = dict(
                    co_pair_win_rate=across(mode+"_pair_win_rate"),
                    co_mean_pair_margin=across(mode+"_mean_pair_margin"),
                    co_i_top1_rate=across(mode+"_i_top1_rate"),
                    drop_j_i_top1_rate=f["win_rate"],
                    drop_direction_difference=f["win_rate"]-r["win_rate"],
                    drop_handoff_j_to_i_rate=f["handoff_rate"],
                )
            edges.append(edge)
            if j == rival:
                for block, cols in blocks.items():
                    for col, arr in cols.items():
                        arr[idx] = edge[block][col]
    return blocks, edges
