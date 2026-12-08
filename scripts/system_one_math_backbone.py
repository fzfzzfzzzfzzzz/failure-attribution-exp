"""Native causal-LM controls on the same visible questions and ordered options."""
import hashlib
import string

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from system_one_lm_baselines import parse_answer, render


class Backbone:
    def __init__(self, path, mode, device, revision, chat=False, max_new_tokens=256):
        self.mode = mode
        self.device = device
        self.chat = chat
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(path, revision=revision, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, revision=revision, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa").eval().to(device)
        self.dtype = str(self.model.dtype)

    @torch.inference_mode()
    def predict(self, state, question, options, **unused):
        letters = string.ascii_uppercase[:len(options)]
        if len(letters) != len(options):
            raise ValueError("More than 26 options")
        row = dict(qid="answer", evidence=state, instruction=question,
                   candidates=[dict(id=c, text=o) for c, o in zip(letters, options)])
        prompt = render(row, cot=self.mode == "cot")
        if self.chat:
            prompt = self.tok.apply_chat_template([dict(role="user", content=prompt)],
                tokenize=False, add_generation_prompt=True, enable_thinking=self.mode == "cot")
        ids = self.tok.encode(prompt, add_special_tokens=False)
        seq = torch.tensor([ids], device=self.device)
        ans = dict(input_tokens=len(ids), output_tokens=0,
                   prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        if self.mode == "option_logits":
            continuations = [self.tok.encode(prompt + " " + c, add_special_tokens=False) for c in letters]
            if not all(x[:-1] == ids for x in continuations):
                raise ValueError("Option labels are not single continuation tokens")
            indices = [x[-1] for x in continuations]
            if len(set(indices)) != len(options):
                raise ValueError("Token ID collision")
            z = self.model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[0,-1,indices].double()
            ans.update(choice_index=z.argmax().item(), probabilities=z.softmax(0).tolist(),
                       option_logits=z.tolist())
        else:
            generated = self.model.generate(input_ids=seq, attention_mask=torch.ones_like(seq),
                do_sample=False, max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tok.eos_token_id, use_cache=True)[0,len(ids):]
            raw = self.tok.decode(generated.tolist(), skip_special_tokens=False)
            visible = self.tok.decode(generated.tolist(), skip_special_tokens=True)
            if self.chat and self.mode == "cot" and prompt.rstrip().endswith("<think>"):
                visible = raw.split("</think>", 1)[-1] if "</think>" in raw else ""
                for special in self.tok.all_special_tokens:
                    visible = visible.replace(special, "")
            letter, rule = parse_answer(visible, row)
            ans.update(choice_index=letters.index(letter) if letter else None, probabilities=None,
                generated=raw, parse_rule=rule, output_tokens=generated.numel(),
                hit_cap=generated.numel() == self.max_new_tokens)
        return ans
