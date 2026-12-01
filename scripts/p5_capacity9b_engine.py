"""Change only checkpoint size; preserve the paired 4B prompt and sampler seed."""
from p2_common import body_hash
from p5_reasoning_prompt import qwen_prompt as original_prompt
from p5_reasoning_sampling import sampler_seed
import p5_prefix_engine

MODES = {'qwen3.5-9b:direct': 'qwen3.5-4b:direct', 'qwen3.5-9b:think': 'qwen3.5-4b:think'}
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'


def paired_request(request):
    if request['model'] not in MODES:
        raise ValueError('capacity control requires explicit 9B model ID')
    return {**request, 'model': MODES[request['model']]}


def qwen_prompt(request, tokenizer):
    return original_prompt(paired_request(request), tokenizer)


def predict(request, model, tokenizer, manifest, kernel, isolation, server_sha256):
    if manifest['repo'] != 'Qwen/Qwen3.5-9B' or manifest['revision'] != REVISION:
        raise ValueError('unexpected capacity checkpoint')
    paired = paired_request(request)
    response = p5_prefix_engine.predict(paired, model, tokenizer, manifest, kernel, isolation, server_sha256)
    response['model'] = 'qwen3.5-9b'
    response['public_request_sha256'] = body_hash(request)
    response['provenance'].update(model_repo=manifest['repo'],
        paired_prompt_seed_request_sha256=body_hash(paired),
        paired_seed=sampler_seed(paired),
        adaptation='Only model-ID normalization for unchanged 4B prompt formatter and paired request-derived seed; actual weights and public model identity are 9B.')
    return response
