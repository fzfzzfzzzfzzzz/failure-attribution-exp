"""Explicit per-public-request sampler settings; no labels or reference answers."""
import hashlib
from p2_common import body_hash


def sampler_seed(request):
    return int(hashlib.sha256(('I48-fixed-seed:'+body_hash(request)).encode()).hexdigest()[:8],16)


def presence_penalty(prompt_length, penalty):
    class Processor:
        def __call__(self, input_ids, scores):
            result=scores.clone()
            for batch in range(input_ids.shape[0]):
                seen=input_ids[batch,prompt_length:].unique()
                result[batch,seen]-=penalty
            return result
    return Processor()
