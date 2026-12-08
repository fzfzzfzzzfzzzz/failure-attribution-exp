"""Build and validate the frozen paired D46-style counterfactual register experiment."""
import hashlib
import itertools
import json
import operator
import random
import re
import string
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/system_one_followup_20261204"
SEED = "cf-20261204-v1"
TOPOLOGIES = ("one_step", "two_step_chain", "three_step_chain", "three_op_merge")
HINTS = ("none", "correct", "wrong", "irrelevant")
DIMS = {"one_step": (1, 1, 1, 1), "two_step_chain": (2, 2, 1, 1),
        "three_step_chain": (3, 3, 1, 2), "three_op_merge": (3, 2, 2, 1)}
HEADER = "Each register contains a digit from 0 to 9. Evaluate the following assignments."
HINT = "\nIntermediate state:\n"
DIGITS = set(range(10))
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def sha(body):
    return hashlib.sha256(body).hexdigest()


def rng_for(*parts):
    return random.Random("/".join(map(str, (SEED, *parts))))


def evaluate(x, op, y):
    return OPS[op](x, y) % 10


def constant(rng, op):
    return rng.choice([3, 7, 9] if op == "*" else list(range(1, 10)))


def latin_positions(split, topology, block):
    rng = rng_for("slots", split, topology, block)
    slots = list(range(5))
    offset = list(range(5))
    ids = list(range(5))
    for values in (slots, offset, ids):
        rng.shuffle(values)
    return [[slots[(i + j) % 5] for i in ids] for j in offset]


def build_program(split, topo, i, seen):
    rng = rng_for(split, topo, i)
    nops, depth, width, suffix_depth = DIMS[topo]
    # Within each split use the same operator-pair schedule for the two 3-op topologies.
    schedule = list(itertools.product("+-*", repeat=2))
    rng_for("primitive_schedule", split, i // 9).shuffle(schedule)
    f, g = schedule[i % 9]
    ops = ["+", "-"] if i % 2 == 0 else ["-", "+"]
    slots = latin_positions(split, topo, i // 5)[i % 5]
    for _ in range(100000):
        x, y, z = rng.sample(range(10), 3)
        k, d = constant(rng, f), constant(rng, g)
        checkpoint = (x, y) if nops == 1 else (evaluate(x, f, k), evaluate(y, f, k))
        golds = {}
        for oi, bi in itertools.product(range(2), repeat=2):
            p = checkpoint[bi]
            left = evaluate(p, g, d) if topo == "three_step_chain" else p
            right = evaluate(z, g, d) if topo == "three_op_merge" else z
            golds[oi, bi] = evaluate(left, ops[oi], right)
        values = set(golds.values())
        if len(values) != 4 or values & set(checkpoint):
            continue
        # Exclude repeats modulo register renaming, swap orientation, declaration order and menu.
        signature = (topo, tuple(sorted((x, y))), z, (f, k) if nops >= 2 else None, (g, d) if nops == 3 else None)
        if signature not in seen:
            seen.add(signature)
            break
    else:
        raise ValueError(f"Could not satisfy design constraints for {split}/{topo}/{i}")
    names = rng.sample(string.ascii_uppercase, 9)
    a, b, c, u, v, p, m, s, out = names
    unused_values = list(checkpoint)
    rng.shuffle(unused_values)
    declaration_order = rng.sample([a,b,c,u,v], 5)
    mirror_first = rng.randrange(2)
    reverse_hint = rng.randrange(2)
    flip_noise = rng.randrange(2)
    menu = [None] * 5
    for j, digit in enumerate([*golds.values(), rng.choice(sorted(DIGITS - values - set(checkpoint)))]):
        menu[slots[j]] = str(digit)
    program = f"CF/{split}/{topo}/{i:02d}"
    rows = []
    for oi, bi in itertools.product(range(2), repeat=2):
        roots = {a:(x,y)[bi], b:(y,x)[bi], c:z, u:unused_values[0], v:unused_values[1]}
        lines = [HEADER] + [f"{name} = {roots[name]}." for name in declaration_order]
        left, right = a, c
        relevant, mirror = a, b
        if nops >= 2:
            pair = [f"{p} = ({a} {f} {k}) mod 10.", f"{m} = ({b} {f} {k}) mod 10."]
            lines.extend(pair[::-1] if mirror_first else pair)
            left = relevant = p
            mirror = m
        if topo == "three_step_chain":
            lines.append(f"{s} = ({p} {g} {d}) mod 10.")
            left = s
        if topo == "three_op_merge":
            lines.append(f"{s} = ({c} {g} {d}) mod 10.")
            right = s
        lines.extend([f"{out} = ({left} {ops[oi]} {right}) mod 10.", f"What is the value of {out}?"])
        body = "\n".join(lines)
        cv, dv = checkpoint[bi], checkpoint[1-bi]
        binds = {"none": [], "correct": [(relevant, cv), (mirror, dv)],
                 "wrong": [(relevant, dv), (mirror, cv)], "irrelevant": [(u, roots[u]), (v, roots[v])]}
        base = f"{program}/o{oi}b{bi}"
        for hint, pairs in binds.items():
            if (flip_noise if hint == "irrelevant" else reverse_hint):
                pairs = pairs[::-1]
            prompt = body + (HINT + "\n".join(f"{n} = {val}." for n,val in pairs) if pairs else "")
            gold = golds[oi, bi]
            wrong = golds[oi, 1-bi]
            rows.append(dict(item_id=f"{base}/{hint}", base_id=base, program_id=program,
                benchmark="RegisterMod10-PairedCF", split=split, group="controlled", category="register arithmetic",
                shape=topo, topology=topo, depth=depth, width=width, operator_count=nops,
                displayed_operator_count=nops + int(nops >= 2), checkpoint_suffix_depth=suffix_depth,
                terminal_operation=ops[oi], op_level=oi, binding_level=bi, hint_condition=hint,
                variant="original" if hint=="none" else hint, question=prompt, choices=menu, option_ids=list("ABCDE"),
                gold=menu.index(str(gold)), gold_value=gold, wrong_suffix_value=wrong, wrong_suffix_index=menu.index(str(wrong)),
                hint_register=relevant, mirror_register=mirror, hint_value=dict(pairs).get(relevant),
                hint_assignments=pairs, swapped_registers=[a,b]))
    return rows


# Independent interpreter consumes displayed English assignments, not generator metadata or arithmetic helpers.
ASSIGN = re.compile(r"([A-Z]) = (\d)\.")
STEP = re.compile(r"([A-Z]) = \(([A-Z]) ([*+\-]) ([A-Z]|\d)\) mod 10\.")


def parse(question):
    body, *tail = question.split(HINT)
    header, *lines, query = body.splitlines()
    assert header == HEADER and re.fullmatch(r"What is the value of [A-Z]\?", query)
    ops = []
    for line in lines:
        simple = ASSIGN.fullmatch(line)
        ops.append(simple.groups() if simple else STEP.fullmatch(line).groups())
    hints = {n:int(v) for line in (tail[0].splitlines() if tail else []) for n,v in [ASSIGN.fullmatch(line).groups()]}
    return ops, query[-2], hints


def replay(ops, interventions=None):
    state = {}
    dag = {}
    for dest,*args in ops:
        assert dest not in state
        deps = []
        if len(args) == 1:
            result = int(args[0])
        else:
            aa, sign, bb = args
            lhs = state[aa]
            rhs = int(bb) if bb.isdigit() else state[bb]
            result = (lhs + rhs if sign == "+" else lhs - rhs if sign == "-" else lhs * rhs) % 10
            deps = [v for v in (aa,bb) if not v.isdigit()]
        state[dest] = (interventions or {}).get(dest, result)
        dag[dest] = deps
    return state,dag


def text_numbers(q):
    return Counter(re.findall(r"\d+", q))


def validate(rows, expected):
    groups = defaultdict(dict)
    assert len(rows) == expected*4*16
    assert len({r["item_id"] for r in rows}) == len(rows)
    positions = defaultdict(Counter)
    for r in rows:
        key = r["op_level"], r["binding_level"], r["hint_condition"]
        cell = groups[r["program_id"]]
        assert key not in cell
        cell[key] = r
        ops,target,hints = parse(r["question"])
        state,dag = replay(ops)
        ancestors = set()
        def depth(node):
            ancestors.add(node)
            return 1+max(map(depth, dag[node])) if dag[node] else 0
        assert depth(target) == r["depth"]
        assert sum(bool(dag[n]) for n in ancestors)==r["operator_count"]
        assert sum(map(bool,dag.values()))==r["displayed_operator_count"]
        gold = int(r["choices"][r["gold"]])
        wrong = int(r["choices"][r["wrong_suffix_index"]])
        assert state[target] == r["gold_value"] == gold != wrong == r["wrong_suffix_value"]
        assert not set(hints.values()) & set(map(int,r["choices"]))
        predicted = replay(ops,hints)[0][target]
        assert predicted == (wrong if key[-1]=="wrong" else gold)
        if key[-1] == "irrelevant":
            assert not set(hints) & ancestors
        if key[-1] in ("correct","irrelevant"):
            assert all(state[k]==v for k,v in hints.items())
        if key[-1] == "none":
            positions[(r["topology"],*key[:2])][r["gold"]]+=1
    for cell in groups.values():
        assert len(cell)==16 and len({tuple(r["choices"]) for r in cell.values()})==1
        assert len({r["gold_value"] for r in cell.values()})==4
        assert len({r["question"].split(HINT)[0] for r in cell.values()})==4
        for oi,bi in itertools.product(range(2),repeat=2):
            plain=cell[oi,bi,"none"]
            assert plain["wrong_suffix_value"]==cell[oi,1-bi,"none"]["gold_value"]
            other=cell[1-oi,bi,"none"]["question"]
            assert sum(a!=b for a,b in zip(plain["question"],other,strict=True))==1
            before,target,_=parse(plain["question"])
            after,_,_=parse(cell[oi,1-bi,"none"]["question"])
            diff=[(left,right) for left,right in zip(before,after,strict=True) if left!=right]
            assert len(diff)==2 and all(len(a)==len(b)==2 and a[0]==b[0] for a,b in diff)
            assert sorted(a[1] for a,b in diff)==sorted(b[1] for a,b in diff)
        for hint_set in (["none"],["correct","wrong","irrelevant"]):
            qs=[r["question"] for r in cell.values() if r["hint_condition"] in hint_set]
            assert len({tuple(sorted(text_numbers(q).items())) for q in qs})==1
            assert len({len(q) for q in qs})==1
    assert len(groups)==4*expected
    if expected%5==0:
        assert all(set(hist.values())=={expected//5} and len(hist)==5 for hist in positions.values())


def previous():
    manifest = {}
    bodies = set()
    for name in ("system_one_d123_20261202","system_one_d46_20261203"):
        for path in sorted((ROOT/"results"/name).glob("*.jsonl")):
            subset=set()
            for line in path.read_bytes().splitlines():
                q=json.loads(line).get("evidence")
                if isinstance(q,str) and q.startswith(HEADER):
                    subset.add(q.split(HINT)[0])
            if subset:
                manifest[path.relative_to(ROOT).as_posix()]=dict(unique_bodies=len(subset),sha256=sha(path.read_bytes()))
                bodies.update(subset)
    if not manifest:
        raise ValueError("Missing D123/D46 source programs")
    return bodies,manifest


def emit(path, body):
    if path.is_file() and path.read_bytes()!=body:
        raise ValueError(f"Frozen {path} differs; a revised design requires a separate version.")
    if not path.exists():
        path.write_bytes(body)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    historical,history_sources=previous()
    seen=set()
    manifest={"version":SEED,"seed":SEED,"historical_unique_bodies":len(historical),"historical_sources":history_sources,"splits":{}}
    for split,n,filename in (("confirm",30,"counterfactual.jsonl"),("smoke",1,"smoke.jsonl")):
        rows=[r for topo in TOPOLOGIES for i in range(n) for r in build_program(split,topo,i,seen)]
        validate(rows,n)
        bodies={r["question"] for r in rows if r["hint_condition"]=="none"}
        assert len(bodies)==4*4*n and bodies.isdisjoint(historical)
        historical.update(bodies)
        rng_for("order",split).shuffle(rows)
        blob=b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rows)
        emit(OUT/filename,blob)
        manifest["splits"][split]=dict(file=filename,sha256=sha(blob),rows=len(rows),programs=n*4,
          independent_per_topology=n,distinct_program_bodies=len(bodies),historical_body_hits=0,
          wrong_target_available=sum(r["hint_condition"]=="wrong" for r in rows),
          gold_letter_counts=dict(sorted(Counter(r["option_ids"][r["gold"]] for r in rows).items())))
    manifest["generator_sha256"]=sha(Path(__file__).read_bytes())
    emit(OUT/"counterfactual_manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())
    print(json.dumps(manifest["splits"],indent=2))


if __name__=="__main__":
    main()
