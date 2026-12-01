import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_reasoning_sampling import presence_penalty, sampler_seed


def test_presence_penalty_is_unique_and_excludes_prompt():
    torch=pytest.importorskip('torch')
    processor=presence_penalty(3,1.5)
    source=torch.zeros(1,6)
    result=processor(torch.tensor([[0,1,2,3,3,4]]),source)
    assert result.tolist()==[[0,0,0,-1.5,-1.5,0]]
    assert source.sum().item()==0


def test_seed_is_stable_and_uses_public_body():
    request=dict(model='qwen3.5-4b:think',state='Observation',questions={'decisive_step':dict(type='choice',instructions='Choose',criteria={'a':'A','b':'B'})})
    assert sampler_seed(request)==sampler_seed(dict(request))
    assert sampler_seed(request)!=sampler_seed({**request,'state':'Other observation'})
