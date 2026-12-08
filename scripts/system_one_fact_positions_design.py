"""Locate edited facts and nearby text from offsets alone, before scoring the position arms."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from tokenizers import Tokenizer
import tokenizers

from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write


OUT = ROOT / "results/system_one_fact_positions_20261203/design"
PREVIOUS = ROOT / "results/system_one_fact_following_20261203/design"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
TOK_FILE = ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots" / REVISION / "tokenizer.json"
PAIR_DIGEST = "7e921e2c403c2157cecbb960df11d9f2197fb18046a2a25feb88d372d7ebe161"


def endpoint(public, tokenizer, start, value):
    text = public["evidence"]
    stop = start + len(value)
    assert text[start:stop] == value and text.isascii() and "<|" not in text
    encoded = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoded.offsets
    n = len(encoded.ids)
    assert n >= 8
    equal = [(k*n+7)//8 for k in range(1,9)]
    positions = [j for j,(a,b) in enumerate(offsets, start=1) if a < stop and b > start]
    assert positions and offsets[positions[-1]-1][1] == stop
    # A control is the final token of a whole unchanged ASCII word in the suffix.
    # It must have exactly the same byte tokens and letters at both endpoints.
    words = {}
    for m in re.finditer(r"[A-Za-z]+", text[stop:]):
        left, right = stop + m.start(), stop + m.end()
        word_positions = [j for j,(a,b) in enumerate(offsets, start=1) if a < right and b > left]
        j = word_positions[-1]
        if offsets[j-1][1] != right or offsets[word_positions[0]-1][0] < stop:
            continue
        words[(m.start(), m.end())] = (j,m.group(),tuple(encoded.ids[k-1] for k in word_positions))
    return dict(opaque_id=public["opaque_id"], token_ids=encoded.ids, offsets=offsets,
                equal=equal, fact=positions[-1], fact_positions=positions, span=[start, stop],
                words=words, text=text)


def fits(equal, slot, pos):
    left = equal[slot-1] if slot else 0
    right = equal[slot+1] if slot+1 < len(equal) else equal[-1]+1
    return left < pos < right


def choose(old, new):
    rows = [old, new]
    feasible = []
    for slot in range(8):
        if not all(fits(r["equal"], slot, r["fact"]) for r in rows):
            continue
        for interval in old["words"].keys() & new["words"].keys():
            before, after = [r["words"][interval] for r in rows]
            if before[1:] != after[1:]:
                continue
            locations = [before[0], after[0]]
            if not all(fits(r["equal"], slot, pos) and pos not in r["equal"] and pos > r["fact"]
                       for r,pos in zip(rows,locations,strict=True)):
                continue
            distances = [abs(r["equal"][slot] - r["fact"]) for r in rows]
            rank = (sum(distances), max(distances), interval[0], slot)
            feasible.append((rank,slot,interval))
    if not feasible:
        raise ValueError(f"No collision-free common slot and downstream control for {old['opaque_id']}")
    _,slot,interval = min(feasible)
    return slot,interval


def plans(pair, public, tokenizer):
    start = pair["edit_offset"]
    ends = []
    for side,field in (("original","original_fact"), ("edited","replacement_fact")):
        obj = public[pair[side+"_id"]]
        assert obj["evidence"] == pair["evidence_"+side]
        ends.append(endpoint(obj, tokenizer, start, pair[field]))
    old, new = ends
    assert old["text"][:start] == new["text"][:start]
    assert old["text"][old["span"][1]:] == new["text"][new["span"][1]:]
    slot, interval = choose(old, new)
    position_rows = []
    for row in ends:
        near, word, _ = row["words"][interval]
        equal = row["equal"]
        fact_arm,near_arm = equal.copy(), equal.copy()
        fact_arm[slot],near_arm[slot] = row["fact"],near
        for arm in (equal,fact_arm,near_arm):
            assert len(arm)==len(set(arm))==8 and sorted(arm)==arm
        assert sum(a!=b for a,b in zip(near_arm,equal,strict=True)) == 1
        assert sum(a!=b for a,b in zip(near_arm,fact_arm,strict=True)) == 1
        assert near_arm != equal and near_arm != fact_arm
        a,b = row["span"]
        text = row["text"]
        position_rows.append(dict(opaque_id=row["opaque_id"], positions=dict(equal=equal,fact=fact_arm,near=near_arm),
            uniform_positions=equal, fact_positions=fact_arm, nearby_positions=near_arm, slot_index=slot,
            token_ids=row["token_ids"], offsets=row["offsets"],
            fact_char_span=[a,b], fact_text=text[a:b], fact_token_span=row["fact_positions"],
            fact_token_position=row["fact"], nearby_token_position=near, near_word=word,
            near_word_span=[b+interval[0],b+interval[1]],
            near_token_text=text[slice(*row["offsets"][near-1])], fact_equals_uniform=fact_arm==equal,
            fact_to_near_tokens=near-row["fact"], uniform_to_fact_tokens=row["fact"]-equal[slot],
            uniform_to_near_tokens=near-equal[slot]))
    same_len=len(old["token_ids"])==len(new["token_ids"])
    audit=dict(panel=pair["panel"], qid=pair["qid"], original_id=old["opaque_id"],edited_id=new["opaque_id"],
               same_token_length=same_len,slot_index=slot,near_word=position_rows[0]["near_word"],
               original_fact_equals_uniform=position_rows[0]["fact_equals_uniform"],
               edited_fact_equals_uniform=position_rows[1]["fact_equals_uniform"],
               near_token_distances=[r["fact_to_near_tokens"] for r in position_rows])
    return position_rows, audit


def run():
    assert digest(PREVIOUS/"pairs.jsonl") == PAIR_DIGEST
    pairs = [r for r in lines(PREVIOUS/"pairs.jsonl") if r["family"]=="explicit_intermediate"]
    endpoint_ids = {r[k] for r in pairs for k in ("original_id","edited_id")}
    public = {r["opaque_id"]:r for r in lines(PREVIOUS/"public.jsonl") if r["opaque_id"] in endpoint_ids}
    assert Counter(p["panel"] for p in pairs) == {"primary":12,"archive":3}
    tokenizer = Tokenizer.from_file(str(TOK_FILE))
    rows,records=[],[]
    for p in pairs:
        ends,audit = plans(p,public,tokenizer)
        rows.extend(ends)
        records.append(audit)
    assert {r["opaque_id"] for r in rows} == endpoint_ids and len(rows)==len(endpoint_ids)==30
    write(OUT/"positions.jsonl",serialize(rows))
    write(OUT/"position_pairs.jsonl",serialize(records))
    manifest = dict(source_pairs=PAIR_DIGEST, public_sha256=digest(PREVIOUS/"public.jsonl"),
                    source_code_sha256=digest(Path(__file__)), model_tokenizer_revision=REVISION,
                    tokenizer_json_sha256=digest(TOK_FILE), tokenizer_library=tokenizers.__version__,
                    physical_positions="KEV state marker at 0; stem rows are positions 1..T. The arrays are slot order at both layers.",
                    policy="Across both endpoints use same slot, nearest fact by summed then maximum absolute distance to old slot, subject to preserving 8 sorted distinct positions under all three interventions. Next choose earliest unchanged tokenizable complete ASCII word after edit with matched word token IDs whose end differs from all original slots in each endpoint. Ties prefer lower slot. Keep pre-existing fact/equidistant overlaps. All joins by opaque ID.",
                    results_sha256={name:digest(OUT/name) for name in ("positions.jsonl","position_pairs.jsonl")},
                    panels=dict(Counter(r["panel"] for r in records)),endpoints=len(rows),
                    primary_same_token_length=sum(r["panel"]=="primary" and r["same_token_length"] for r in records),
                    fact_equals_uniform_endpoints=sum(r["fact_equals_uniform"] for r in rows),
                    fact_to_near_token_range=[min(r["fact_to_near_tokens"] for r in rows),max(r["fact_to_near_tokens"] for r in rows)])
    write(OUT/"position_manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2).encode())
    print(json.dumps(manifest,ensure_ascii=True))


def verify_remote(path):
    actual={r["opaque_id"]:r for r in lines(path)}
    plans=lines(OUT/"positions.jsonl")
    assert {r["opaque_id"] for r in plans} == set(actual)
    for r in plans:
        other = actual[r["opaque_id"]]
        assert r["token_ids"] == other["token_ids"]
        assert r["offsets"] == other["offsets"]
        assert r["uniform_positions"] == other["uniform_positions"]
    check=dict(matched=len(plans),token_ids_equal=True,offsets_equal=True,uniform_positions_equal=True,
               positions_sha256=digest(OUT/"positions.jsonl"),remote_tokens_sha256=digest(path))
    write(OUT/"position_replay.json",json.dumps(check,indent=2).encode())
    print(json.dumps(check))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-remote",type=Path)
    args=parser.parse_args()
    if args.verify_remote:
        verify_remote(args.verify_remote)
    else:
        run()
