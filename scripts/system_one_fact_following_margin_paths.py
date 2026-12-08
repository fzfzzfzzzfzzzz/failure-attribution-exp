"""Descriptive decomposition of saved two-by-two memory swaps, without new model calls."""
from collections import defaultdict
import json
from statistics import mean, median

from system_one_fact_following_freeze import OUT, digest, lines, serialize, write


def main():
    live_file = OUT / "analysis/scored.jsonl"
    swap_file = OUT / "memory/scored.jsonl"
    observed = {(r["original_id"], r["method"], r["seed"]): r for r in lines(live_file)}
    swaps = {(r["original_id"], r["method"], r["seed"], r["anchor"]): r for r in lines(swap_file)}
    rows = []
    grouped = defaultdict(lambda: defaultdict(list))
    for (item, method, seed), record in observed.items():
        if method == "native":
            continue
        original, edited = (swaps[item, method, seed, condition] for condition in ("original", "edited"))
        # Corners of F(query/state, memory), inclusive of the native margin at the query endpoint.
        a, b = original["margin_original"], original["margin_edited"]
        c, d = edited["margin_original"], edited["margin_edited"]
        native = observed[item, "native", None]["margin_change"]
        memory = ((b-a) + (d-c)) / 2
        state = ((c-a) + (d-b)) / 2 - native
        full = record["margin_change"]
        assert abs(full - (native + state + memory)) < .001
        values = dict(native=native, reader_state=state, reader_memory=memory, full=full)
        rows.append(dict(family=record["family"], panel=record["panel"], qid=record["qid"],
                         method=method, seed=seed, **values))
        grouped[record["family"], record["panel"], method][record["qid"]].append(values)
    summary = []
    for (family, panel, method), questions in grouped.items():
        fields = {}
        for part in ("native", "reader_state", "reader_memory", "full"):
            values = [mean(seed[part] for seed in seeds) for seeds in questions.values()]
            fields[part] = dict(mean=mean(values), median=median(values), positive_questions=sum(v>0 for v in values))
        summary.append(dict(family=family, panel=panel, method=method, n=len(questions), components=fields))
    dest = OUT / "margin_paths"
    write(dest/"per_question_seed.jsonl", serialize(rows))
    write(dest/"summary.json", json.dumps(dict(
        measure="Margin of new correct option minus old correct option, in raw logits.",
        decomposition="Symmetric two-order finite difference on observed 2x2 states, splitting query-memory interaction equally. Reader state includes scoring features and query. Descriptive; values are signed and have model-specific scale.",
        live_sha256=digest(live_file), swaps_sha256=digest(swap_file), panels=summary), indent=2).encode())
    for s in summary:
        if s["panel"]=="primary":
            print(s["family"], s["method"], s["n"], {k:round(v["mean"], 3) for k,v in s["components"].items()})


if __name__ == "__main__":
    main()
