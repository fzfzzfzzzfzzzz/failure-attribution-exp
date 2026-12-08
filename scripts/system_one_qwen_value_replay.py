"""Replay both prompts and decode the blind Qwen generation from saved token IDs."""

import csv
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import statistics

from tokenizers import AddedToken, Tokenizer

from system_one_lm_baselines import DIRECT, lines, render, sha


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/system_one_native_value_choice_20261203"
NEW = ROOT / "results/system_one_qwen_value_choice_20261203"
NUMERIC = re.compile(r"(?<![\d.,])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    spec = json.loads((NEW / "design/protocol.json").read_bytes())
    model_dir = ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots" / spec["revision"]
    tokenizer_path = model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_config = model_dir / "tokenizer_config.json"
    added = json.loads(tokenizer_config.read_bytes())["added_tokens_decoder"]
    # Register checkpoint tokens such as <think> that are stored only in tokenizer_config.json.
    for index, token in sorted(added.items(), key=lambda item: int(item[0])):
        if tokenizer.token_to_id(token["content"]) is None:
            register = tokenizer.add_special_tokens if token["special"] else tokenizer.add_tokens
            register([AddedToken(**token)])
        assert tokenizer.token_to_id(token["content"]) == int(index)
    special_ids = {int(i) for i, token in added.items() if token["special"]}
    public = lines(OLD / "design/public.jsonl")
    first = lines(NEW / "online_first/predictions.jsonl")
    generated = lines(NEW / "online_generate/predictions.jsonl")
    with (NEW / "analysis/per_question.csv").open(encoding="utf8", newline="") as f:
        scored = {r["opaque_id"]: r for r in csv.DictReader(f)}
    assert len(public) == len(first) == len(generated) == len(scored) == 384
    assert sha(OLD / "design/public.jsonl") == spec["public_sha256"]
    assert sha(OLD / "design/key.jsonl") == spec["key_sha256"]
    assert sha(OLD / "online/predictions.jsonl") == spec["native_predictions_sha256"]
    arms = defaultdict(list)
    for row, step, gen in zip(public, first, generated, strict=True):
        uid = row["opaque_id"]
        assert uid == step["opaque_id"] == gen["opaque_id"]
        item = scored[uid]
        single = render(row)
        assert single.endswith(DIRECT) and text_sha(single) == step["prompt_sha256"]
        ids = tokenizer.encode(single, add_special_tokens=False).ids
        assert text_sha(json.dumps(ids, separators=(",", ":"))) == step["input_ids_sha256"]
        letters = [c["id"] for c in row["candidates"]]
        for letter, token in zip(letters, step["letter_token_ids"], strict=True):
            assert tokenizer.encode(single + " " + letter, add_special_tokens=False).ids == ids + [token]
        worked = single.removesuffix(DIRECT) + spec["generation_suffix"]
        assert worked == gen["prompt"] and text_sha(worked) == gen["prompt_sha256"]
        assert tokenizer.encode(worked, add_special_tokens=False).ids == gen["prompt_ids"]
        visible_ids = [i for i in gen["completion_ids"] if i not in special_ids]
        assert tokenizer.decode(visible_ids, skip_special_tokens=False) == gen["completion"]
        assert item["completion"] == gen["completion"] and item["qwen_generate_prediction"] == (gen["predicted_option"] or "")
        assert item["qwen_first_prediction"] == letters[step["logits"].index(max(step["logits"]))]
        menu = {c["id"]: Decimal(c["text"]) for c in row["candidates"]}
        numbers = {Decimal(n.replace(",", "")) for n in NUMERIC.findall(row["evidence"])}
        arms[item["modality"]].append((step, numbers & set(menu.values()), menu[item["gold"]]))
    summary = {}
    for modality, samples in arms.items():
        summary[modality] = dict(
            endpoints=len(samples),
            gold_present_as_standalone_numeral=sum(gold in matches for _, matches, gold in samples),
            only_gold_overlaps_with_menu=sum(matches == {gold} for _, matches, gold in samples),
            any_visible_incorrect_menu_number=sum(bool(matches - {gold}) for _, matches, gold in samples),
            unconstrained_first_token_histogram=dict(Counter(step["vocab_argmax_text"] for step, _, _ in samples)),
            median_unrestricted_probability_mass_on_six_letters=statistics.median(step["probability_mass_on_six"] for step, _, _ in samples),
            first_token_top_score_ties=sum(step["logits"].count(max(step["logits"])) > 1 for step, _, _ in samples),
        )
    result = dict(tokenizer_sha256=sha(tokenizer_path), tokenizer_config_sha256=sha(tokenizer_config),
                  audit_script_sha256=sha(Path(__file__)),
                  first_prompts_reencoded=len(public), generation_prompts_reencoded=len(public),
                  options_reencoded=6 * len(public), generation_completions_independently_decoded=len(public),
                  modality_summary=summary)
    output = NEW / "analysis/token_replay.json"
    encoded = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    if output.exists():
        assert output.read_bytes() == encoded
    else:
        with output.open("xb") as f:
            f.write(encoded)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
