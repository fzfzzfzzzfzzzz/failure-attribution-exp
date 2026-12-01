import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_reasoning_prompt_scoped import qwen_prompt
from p5_reasoning_sampling import sampler_seed


class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):return json.dumps(messages,ensure_ascii=False)
    def encode(self,prompt,**kwargs):return prompt.split()


def test_log_and_candidates_preserved_and_request_seed_unchanged():
    r=dict(model='qwen3.5-4b:think',state='Task: Return only code.\ns1: Asked for three.\ns2: Returned two.',
        questions={'decisive_step':dict(type='choice',instructions='Find the decisive error.',criteria={'s1':'Planner','s2':'Worker'})})
    original=copy.deepcopy(r);seed=sampler_seed(r);prompt,_=qwen_prompt(r,Tokenizer())
    user=json.loads(prompt)[1]['content']
    assert r['state'] in user and user.index('s1: Planner')<user.index('s2: Worker')
    assert user.index('CLASSIFICATION QUESTION')<user.index('BEGIN OBSERVATION_LOG_')
    assert r==original and sampler_seed(r)==seed


def test_engine_formatter_is_restored_after_inference_exception(monkeypatch):
    import p5_scoped_prefix_engine as scoped
    old=scoped.engine.qwen_prompt
    def fails(*args,**kwargs):raise RuntimeError('fake failure')
    monkeypatch.setattr(scoped.engine,'predict',fails)
    import pytest
    with pytest.raises(RuntimeError):scoped.predict(None)
    assert scoped.engine.qwen_prompt is old
