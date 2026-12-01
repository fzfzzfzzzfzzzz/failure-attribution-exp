from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import p5_capacity9b_engine as capacity
from p2_common import body_hash
from p5_reasoning_sampling import sampler_seed


def test_checkpoint_identity_and_paired_seed_are_both_truthful(monkeypatch):
    request = dict(model='qwen3.5-9b:think', state='Observed steps.',
                   questions={'decisive_step': dict(type='choice', instructions='Locate.', criteria={'s1':'One','s2':'Two'})})
    paired = {**request, 'model':'qwen3.5-4b:think'}
    def fake(req, model, tokenizer, manifest, kernel, isolation, server_sha256):
        assert req == paired
        return dict(model='qwen3.5-4b', public_request_sha256=body_hash(req),
                    sampling={'seed':sampler_seed(req)}, provenance={'model_revision':manifest['revision']})
    monkeypatch.setattr(capacity.p5_prefix_engine, 'predict', fake)
    result = capacity.predict(request, None, None, {'repo':'Qwen/Qwen3.5-9B','revision':capacity.REVISION}, {}, 'test', 'server')
    assert request['model'] == 'qwen3.5-9b:think'
    assert result['model'] == 'qwen3.5-9b'
    assert result['public_request_sha256'] == body_hash(request)
    assert result['provenance']['paired_prompt_seed_request_sha256'] == body_hash(paired)
    assert result['sampling']['seed'] == sampler_seed(paired)
    assert result['provenance']['model_revision'] == capacity.REVISION


def test_formatter_receives_unchanged_paired_request(monkeypatch):
    request = {'model':'qwen3.5-9b:direct','state':'fixed','questions':{}}
    def fake(req, tokenizer):
        assert req == {**request, 'model':'qwen3.5-4b:direct'}
        return 'same prompt', [1,2]
    monkeypatch.setattr(capacity, 'original_prompt', fake)
    assert capacity.qwen_prompt(request, None) == ('same prompt', [1,2])
