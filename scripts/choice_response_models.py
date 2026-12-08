"""Frozen native, tree and candidate-independent choice scoring on an answer-blind menu."""
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import socket
import sys
import time


INSTRUCTION = "Choose the correct answer to the question from the available choices."
CI_WEIGHTS = {
    "backbone/model.safetensors": "40b6e8c5947815a50dcb6828fd5e707d2ed08679ccbcce617c648063aed9b0ea",
    "decision_head.pt": "61614b4ccecbba4b1f633faa84e0d0818d3850ea082915c89cabb899e43db7ad",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_weights(path, expected):
    if any(sha(path / name) != digest for name, digest in expected.items()):
        raise ValueError(f"Checkpoint digest mismatch at {path}")


class Runner:
    """Every pool is an independent call to the selector, including outer deletions."""

    def __init__(self, name):
        self.name = name
        self.current = None
        self.prepared = None
        self.forwards = 0
        self.processed = 0

    @contextmanager
    def pool(self, state, menu, instruction=INSTRUCTION, question_id="answer"):
        if self.current is not None:
            raise RuntimeError("A second selection pool cannot share the current pool's state")
        self.current = (state, instruction, question_id, dict(menu))
        try:
            yield self
        finally:
            self.current = self.prepared = None

    def _observe_forward(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = args[0]
        self.forwards += 1
        self.processed += ids.numel()

    def _tree_score(self, state, menu, instruction, question_id, fresh):
        from kev.api import SystemOneRequest, to_record
        from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE, encode
        from kev_liu_tree_who_run import prep_tree

        prepared = None if fresh else self.prepared
        if prepared is None:
            complete = menu if fresh or self.current is None else self.current[3]
            if self.current is not None and not fresh and list(menu) != list(complete):
                raise ValueError("The first tree query must be the complete pool for cost accounting")
            question = dict(type="choice", instructions=instruction, criteria=complete)
            rec, meta = to_record(SystemOneRequest(model="kev-4b", state=state, questions={question_id:question}))
            assert list(complete) == meta[0]["keys"]
            enc = encode(self.tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH,
                         strict=True, option_isolation=True)
            prepared = prep_tree(self.tree, enc, list(complete))
            if self.current is not None and not fresh:
                self.prepared = prepared
        answer, = self.tree.evaluate(prepared, [list(menu)])
        # The shared decision is one additional layer-stack pass; it calls each
        # layer explicitly, so the LM forward hook does not count it.
        self.forwards += 1
        self.processed += 1
        return answer["logits"], answer["n_tokens"]

    def score(self, state, menu, instruction=INSTRUCTION, question_id="answer", fresh=False):
        import torch

        if not isinstance(menu, dict) or not menu or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in menu.items()):
            raise ValueError("The ordered menu must map candidate IDs to text")
        if self.current is not None:
            if self.current[:3] != (state, instruction, question_id) or any(
                    k not in self.current[3] or self.current[3][k] != v for k, v in menu.items()):
                raise ValueError("Evidence, instruction or candidate text changed within pool")
        self.forwards = self.processed = 0
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            if self.name == "native":
                item = dict(state=state, instructions=instruction, question_id=question_id)
                logits, enc = self.native(item, menu)
                tokens = len(enc["ids"])
            elif self.name == "tree":
                logits, tokens = self._tree_score(state, menu, instruction, question_id, fresh)
            else:
                request = dict(sample_id="choice", state=state, instruction=instruction, menu=menu)
                row = self.ci.score(request)
                logits, tokens = row["amit"]["logits"], row["tokens"]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        if list(logits) != list(menu) or not all(map(math.isfinite, logits.values())):
            raise ValueError("Pointer readout did not preserve the candidate IDs")
        if self.forwards < 1 or self.processed < 1:
            raise ValueError("No backbone tokens counted")
        return dict(logits=logits, tokens=tokens, seconds=seconds, forwards=self.forwards,
                    processed_tokens=self.processed)


@contextmanager
def open_model(name, gpu=0, dtype="bf16", label_mode="stable", root=None):
    """Open one singleton-batch offline model worker on the indicated physical GPU."""
    if name not in ("native", "tree", "ci") or dtype not in ("bf16", "fp32") or label_mode != "stable":
        raise ValueError((name, dtype, label_mode))
    root = Path(root or os.environ.get("CHOICE_MODEL_ROOT", Path.cwd())).resolve()
    cache = root / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", KEV_DTYPE=dtype,
                      KEV_BACKEND="torch", KEV_ATTN="sdpa", KEV_FUSED="0", KEV_MERGE="0",
                      KEV_CUDA_GRAPHS="0", KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0",
                      KEV_DATE_FACTS="0", KEV_MAX_BATCH="1", KEV_TRUNCATE_STATES="0", KEV_LORA_SCALE="1")
    sys.path.insert(0, str(root / "vendor/kev"))
    sys.path.append(str(root / "scripts"))

    import fcntl
    import torch

    with ExitStack() as stack:
        lock = stack.enter_context((root / f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(2)
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        precision = torch.bfloat16 if dtype == "bf16" else torch.float32
        runner = Runner(name)
        manifest = dict(name=name, gpu=gpu, host=socket.gethostname(), device=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), transformers=version("transformers"), cuda=torch.version.cuda,
                        dtype=dtype, readout_dtype="fp32", label_mode=label_mode, tf32=False,
                        temperature=1, batch_size=1, source_sha256=sha(__file__), dependencies={})
        if name in ("native", "tree"):
            from kev import api, model as model_module, checkpoint
            import kev_deletion_pilot_infer as pilot

            ckdir = cache / "hub/models--jaredpalmer--kev-4b/snapshots" / pilot.REVISION
            checked_weights(ckdir, pilot.WEIGHTS)
            ck = checkpoint.Checkpoint(str(ckdir))
            assert ck.meta.base_revision == pilot.BASE_REVISION
            tok, model = ck.load("cuda", checkpoint.LoadOptions.from_env())
            assert model.hybrid and not model.training and model.head.temperature == 1 and not model.option_isolation
            assert next(model.lm.parameters()).dtype == precision and model.head.q.weight.dtype == torch.float32
            runner.tok = tok
            deps = [api, model_module, checkpoint, pilot]
            if name == "native":
                runner.native = pilot.native_evaluator(tok, model, stack)
            else:
                import kev_liu_tree
                import kev_liu_tree_who_run
                deps += [kev_liu_tree, kev_liu_tree_who_run]
                runner.tree = kev_liu_tree.TreeScorer(tok, model)
            stack.callback(model.lm.register_forward_pre_hook(runner._observe_forward, with_kwargs=True).remove)
            manifest.update(revision=pilot.REVISION, base_revision=pilot.BASE_REVISION, weights=pilot.WEIGHTS)
        else:
            import who_dev_menu_amit as amit
            sys.path.insert(0, str(amit.SOURCE))
            from data_candidate_independent import CandidateIndependentCollator
            from modeling_candidate_independent_qwen import CandidateIndependentQwen3

            checked_weights(amit.CHECKPOINT, CI_WEIGHTS)
            # Use the official collator and the same length-checked score() as Who&When.
            class CIReader(amit.Scorer):
                def __init__(self):
                    self.model, self.tok = CandidateIndependentQwen3.from_checkpoint(amit.CHECKPOINT, device="cpu")
                    self.model.backbone.to(dtype=precision)
                    self.model.to("cuda").eval()
                    assert all(p.dtype == torch.float32 for n, p in self.model.named_parameters()
                               if not n.startswith("backbone."))
                    self.collator = CandidateIndependentCollator(self.tok,
                                        max_length=self.model.backbone.config.max_position_embeddings)
                    assert self.collator.marker_ids == self.model.special_token_ids
                    self.text_length = lru_cache(maxsize=2048)(
                        lambda x:len(self.tok.encode(x, add_special_tokens=False)))
            runner.ci = CIReader()
            stack.callback(runner.ci.model.register_forward_pre_hook(runner._observe_forward, with_kwargs=True).remove)
            manifest.update(revision=amit.REVISION, source_revision=amit.CODE, weights=CI_WEIGHTS)
            for file in ("data.py","data_candidate_independent.py","modeling_candidate_independent_qwen.py",
                         "modeling_candidate_independent_gemma.py"):
                manifest["dependencies"][file] = sha(amit.SOURCE/file)
            deps = [amit]
        manifest["dependencies"].update({m.__name__:sha(m.__file__) for m in deps})
        runner.metadata = manifest
        yield runner
