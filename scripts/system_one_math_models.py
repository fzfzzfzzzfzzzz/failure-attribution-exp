"""Pinned, native zero-generation adapters. Each request contains only public inputs."""

from dataclasses import dataclass
import math
from pathlib import Path
import string


# Keep the archived Kev size series on its original common generation of releases.
RELEASES = {
    "kev-0.8b": ("jaredpalmer/kev-0.8b", "bf75a6a8848ea6960ff2ed108d9ed44c2941174f"),
    "kev-4b": ("jaredpalmer/kev-4b", "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"),
    "kev-9b": ("jaredpalmer/kev-9b", "b5d8c18e44c60888d138b65cb6507ff0a5a448a0"),
    "kev-27b": ("jaredpalmer/kev-27b", "01b81998019be550f0ae858727df49bac9511195"),
    "sansi-1.4b": ("minnesotanlp/SanSi", "29132e39d9f4f8d07ec6dab399b0c13ef724e7a9"),
    "sansi-2.6b": ("minnesotanlp/SanSi-2.6B", "ce08f611c01d8d7f25683071779dce04a6347f5e"),
    "lev-1.4b": ("songdj/Lev-1.4B", "89cf89563a21d3d23ffe2db6947c179887c31b4c"),
    "ouro-1.4b": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "ouro-2.6b": ("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd"),
    "clef-flash": ("Cloudflare/clef-flash", "22b75507981345858dd152fbd9a6f8c0c4068b0a"),
    "clef": ("Cloudflare/clef", "171287b2571042abec9e7b99752aee58216b0ed0"),
    "jeva-4b": ("LIQIIIII/Jeva-4B", "f78e14e2e9c55e1b6aa1d6a3256ae78b763ac6d1"),
    "jeff-4b": ("jgeuter/Jeff-1.1-Qwen-4B", "e2c4fb2f00189672c77e9d9a1619a8fd4884ab2d"),
    "jevk5-4b": ("alibiserikbay/JevK5", "c4f7fdb3aeab5582336406e78d3bef11bf98833d"),
    "jevk5-9b": ("alibiserikbay/JevK5-9B", "d6521a18a86999190e9d775c915af3d6d6772fc4"),
    "tacit-1.7b": ("morriszjm/Tacit-1.7B", "1cb46fff0ffeefc4965455185074be5c62adccf7"),
    "tacit-2b": ("morriszjm/Tacit-2B", "30d2b95498b42050399fb741311ca1e53d98fe58"),
    "tacit-4b": ("morriszjm/Tacit-4B", "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"),
    "tacit-8b": ("morriszjm/Tacit-8B", "3e4df896ea39d8d651319012dcfd8a1caa1d5cde"),
    "tacit-9b": ("morriszjm/Tacit-9B", "884838f1698d1fd746625b3c20c8ec2be077a183"),
    "laya": ("convaiinnovations/laya", "44240c3b14f06c5559c20adeb61eb6aa89fa2007"),
    "decider-flash": ("perplexity-ai/pplx-decider-flash-v1.3", "3df8d577c17facbdc995536bfb65785f1582a1e6"),
    "decider": ("perplexity-ai/pplx-decider-v1.3", "1e8da83870a39a7213293b152d895c69ca8182e1"),
}


def checked_probabilities(probs, n):
    values = list(map(float, probs))
    if len(values) != n or not all(math.isfinite(p) and 0 <= p <= 1 for p in values):
        raise ValueError("Invalid native choice probabilities")
    if not math.isclose(sum(values), 1.0, abs_tol=2e-5):
        raise ValueError(f"Probability mass {sum(values)} does not sum to one")
    return values


def choice_schema(question, options):
    return {"type": "choice", "instructions": question,
            "criteria": dict(zip(string.ascii_uppercase[:len(options)], options, strict=True))}


@dataclass
class Adapter:
    model_key: str
    repo: str
    revision: str
    device: str
    _predict: object
    max_options: int = 26

    def predict(self, state, question, options, *, loops=None):
        if not isinstance(state, str) or not isinstance(question, str):
            raise TypeError("State and question must be strings")
        if not isinstance(options, (tuple, list)) or not 2 <= len(options) <= self.max_options:
            raise ValueError(f"{self.model_key} requires 2..{self.max_options} options here")
        if any(not isinstance(text, str) or not text.strip() for text in options):
            raise ValueError("Each option must be a nonempty string")
        if loops is not None and not self.model_key.startswith(("sansi-", "ouro-", "lev-")):
            raise ValueError("This model does not accept an explicit loop budget")
        result = self._predict(state, question, list(options), loops)
        probs = checked_probabilities(result["probabilities"], len(options))
        result["probabilities"] = probs
        result.setdefault("choice_index", probs.index(max(probs)))
        result["output_tokens"] = 0
        return result


def load_adapter(model_key, device="cuda:0", *, model_dir=None, backbone_dir=None, revision=None):
    """Use an immutable Hub release or its local snapshot. See SYSTEM_ONE_MATH_MODELS.md."""
    from huggingface_hub import snapshot_download
    import torch

    key = model_key.lower()
    repo, default_revision = RELEASES[key]
    revision = revision or default_revision
    if len(revision) != 40 or any(c not in string.hexdigits for c in revision):
        raise ValueError("Specify an immutable full revision")
    if model_dir is not None:
        path = Path(model_dir).resolve(strict=True)
        if path.parent.name == "snapshots" and path.name != revision:
            raise ValueError(f"Local model snapshot differs from revision {revision}")
    elif key.startswith("kev-"):
        # The native loader limits the download to files required by a Kev release.
        path = f"{repo}@{revision}"
    else:
        path = Path(snapshot_download(repo, revision=revision))
    max_options = 26

    if key == "laya":
        from system_one_math_laya import load_laya_model

        return load_laya_model(path, device)

    if key == "lev-1.4b":
        # OpenLAIR's release exposes its native implementation under the name kev.
        import json
        from kev import api
        from kev.checkpoint import Checkpoint, LoadOptions
        from kev.model import admit

        checkpoint = Checkpoint(str(path))
        if (checkpoint.meta.base, checkpoint.meta.base_revision) != RELEASES["ouro-1.4b"]:
            raise ValueError("Unexpected Lev backbone or revision")
        tokenizer, model = checkpoint.load(device, LoadOptions(temperature=1.0))
        temperatures = json.loads((path / "temperatures.json").read_bytes())["temperatures"]
        depth = model.depth
        if not model.native_loop or depth != 4 or len(temperatures) != depth or min(temperatures) <= 0:
            raise ValueError("Unexpected native Lev loop configuration")

        def predict_lev(state, question, options, loops):
            budget = depth if loops is None else loops
            model.set_depth(budget)
            spec = choice_schema(question, options)
            record, info = api.to_record(api.SystemOneRequest(state=state, questions={"answer": spec}))
            if info[0]["keys"] != list(spec["criteria"]):
                raise ValueError("Native Lev changed the option order")
            encoded = admit(model, tokenizer, record, truncate=False)
            with torch.inference_mode():
                outputs = model.forward_steps_batch([encoded])
                trajectory = [(out[0][0].float()/temp).softmax(-1).tolist()
                              for out, temp in zip(outputs, temperatures[:budget], strict=True)]
            return dict(probabilities=trajectory[-1], loop_probabilities=trajectory,
                        input_tokens=len(encoded["ids"]))

        return Adapter(key, repo, revision, str(device), predict_lev)

    if key.startswith("ouro-"):
        from sansi.model import option_token_ids, render_prompt
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                                    torch_dtype=torch.bfloat16).eval().to(device)
        letters, _ = option_token_ids(tokenizer)

        def predict(state, question, options, loops):
            budget = model.config.total_ut_steps if loops is None else loops
            if type(budget) is not int or not 1 <= budget <= 8:
                raise ValueError("The paired Ouro comparison uses budgets 1..8")
            prompt = render_prompt(dict(state=state, question=question, options=options))
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            # Use the published loop control and native normalized loop outputs.
            # This is the LM-head projection used by OuroForCausalLM.forward
            # with exit_at_step=t, applied to each already-computed state.
            model.model.total_ut_steps = budget
            with torch.inference_mode():
                _, states, _ = model.model(**encoded, use_cache=False)
                scores = [model.lm_head(h[:, -1, :])[0, letters[:len(options)]].float() for h in states]
                history = [s.softmax(-1).tolist() for s in scores]
            if len(history) != budget:
                raise ValueError("Ouro returned a different number of loop states")
            return dict(probabilities=history[-1], input_tokens=encoded.input_ids.shape[1],
                        loop_probabilities=history, loop_budget=budget, option_logits=scores[-1].tolist())

    elif key.startswith("sansi-"):
        from sansi.hub import load
        from sansi.model import encode_batch_hf

        model, tokenizer = load(str(path), device=device, backbone=backbone_dir)

        def predict(state, question, options, loops):
            budget = model.loops if loops is None else loops
            if type(budget) is not int or not 1 <= budget <= model.loops:
                raise ValueError(f"SanSi release supports 1..{model.loops} trained loops")
            n = len(options)
            # Exactly the input and forward used by sansi.hub.decide. Keeping the
            # single encoding lets us record actual tokens without timing it twice.
            item = dict(state=state, question=question, options=options, answer_index=None, k=None,
                        answer_distribution=[1.0 / n] * n, deterministic=False, meta={})
            batch, _ = encode_batch_hf([item], tokenizer, max_len=10**9)
            ids, mask, last, count = (batch[k].to(device) for k in ("ids", "mask", "last", "n_options"))
            with torch.inference_mode(), torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
                outputs = model(ids, mask, last, count, loops=budget)
            history = [checked_probabilities(logits.float().softmax(-1)[0, :n].tolist(), n) for logits in outputs]
            if len(history) != budget:
                raise ValueError("Native model returned a different number of loop readouts")
            return dict(probabilities=history[-1], input_tokens=ids.shape[1], loop_probabilities=history,
                        loop_budget=budget)

    elif key.startswith("kev-"):
        from kev import api
        from kev.checkpoint import Checkpoint, LoadOptions
        from kev.model import admit

        tokenizer, model = Checkpoint(str(path)).load(device, LoadOptions(dtype=torch.bfloat16, attn="sdpa"))

        def predict(state, question, options, loops):
            q = choice_schema(question, options)
            req = api.SystemOneRequest(model=repo, state=state, questions={"answer": q})
            record, info = api.to_record(req)
            encoded = admit(model, tokenizer, record, truncate=False)
            if info[0]["keys"] != list(q["criteria"]) or encoded["state_truncated"]:
                raise ValueError("Native Kev changed or shortened the requested input")
            (p,) = model.probs(encoded)
            return dict(probabilities=p.tolist(), input_tokens=len(encoded["ids"]))

    elif key.startswith("clef"):
        from jev_family_clef import encode_public, load_release_code

        release = load_release_code(path)
        native_device = torch.device(device)
        model, processor = release.load_release_model(path, device=native_device, dtype=torch.bfloat16)

        def predict(state, question, options, loops):
            row = dict(qid="item", question_id="answer", evidence=state, instruction=question,
                       candidates=[dict(id=k, description=v) for k, v in choice_schema(question, options)["criteria"].items()])
            _, _, enc = encode_public(row, release, processor, 16384)
            batch = release.collate_records([enc], processor.tokenizer.pad_token_id, native_device)
            with torch.inference_mode():
                probs = model(batch)[0][0].float().softmax(-1).tolist()
            return dict(probabilities=probs, input_tokens=len(enc.input_ids))

    elif key == "jeva-4b":
        from jeva import Jeva

        model = Jeva.from_pretrained(str(path), device=device, cache="none", truncation="error", local_files_only=True)

        def predict(state, question, options, loops):
            answer = model.predict(state, question, "choice", options, allow_null=False)
            if answer.usage.cached_option_tokens or answer.usage.truncated_tokens:
                raise ValueError("Jeva cached or truncated input")
            probs = [answer.probabilities[str(i)] for i in range(len(options))]
            return dict(probabilities=probs, choice_index=int(answer.choice), input_tokens=answer.usage.input_tokens)

    elif key == "jeff-4b":
        from jeff import JeffModel

        max_options = 16
        model = JeffModel(path, device=device, long_input="refuse", reasoning=False, commit=False)

        def predict(state, question, options, loops):
            q = choice_schema(question, options)
            model.decider.start_request()
            record = model.row(state, q, "answer")
            if [c["id"] for c in record["options"]] != list(q["criteria"]):
                raise ValueError("Jeff changed option order")
            raw_probs, _, tokens, _ = model.decider.decide(record)
            diag = model.decider.last
            if diag["shortened"] or diag["thought"] or diag["output_tokens"]:
                raise ValueError("Unexpected Jeff input shortening or output generation")
            ids = list(q["criteria"])
            answer = model.answer("choice", ids, raw_probs)
            return dict(probabilities=[answer["probabilities"][k] for k in ids],
                        choice_index=ids.index(answer["choice"]), input_tokens=tokens)

    elif key.startswith("jevk5-"):
        from jevk5 import JevK5

        max_options = 16
        model = JevK5(str(path), device=device, graphs=False)

        def predict(state, question, options, loops):
            q = choice_schema(question, options)
            dist, tokens = model.probabilities(state, q)
            return dict(probabilities=[dist[k] for k in q["criteria"]], input_tokens=tokens)

    elif key.startswith("tacit-"):
        from anyjev import Tacit

        model = Tacit.from_pretrained(str(path), device_map=device, adaptive=False)

        def predict(state, question, options, loops):
            if len(set(options)) != len(options):
                raise ValueError("Tacit keys its output by option text and requires distinct options")
            decision = model.decide(state=state, question=question, options=options)
            if decision["route"] != "one_forward":
                raise ValueError("Unexpected generation in Tacit one-forward mode")
            return dict(probabilities=[decision["probs"][k] for k in options],
                        choice_index=options.index(decision["answer"]), input_tokens=decision.get("input_tokens"))

    elif key.startswith("decider"):
        from pplx_decider import Decider

        model = Decider.from_pretrained(path, device=device)

        def predict(state, question, options, loops):
            q = choice_schema(question, options)
            reply = model.decide({"state": state, "questions": {"answer": q}})
            answer = reply["answers"]["answer"]
            ids = list(q["criteria"])
            return dict(probabilities=[answer["probabilities"][k] for k in ids],
                        choice_index=ids.index(answer["choice"]), input_tokens=reply.get("usage", {}).get("input_tokens"))

    return Adapter(key, repo, revision, str(device), predict, max_options)
