"""Map public choice requests into frozen SemIf direct-options-v1, without labels."""
import math
from p2_common import public_parts,body_hash
from p5_semif_vendor import encode_prompt,softmax
from fa_exp.prompts.build import SPECIAL


def rotated_rows(request):
    q=public_parts(request)
    options=[dict(id=k,description=v) for k,v in q['criteria'].items()]
    if SPECIAL.search(request['state']) or SPECIAL.search(q['instructions']) or any(SPECIAL.search(o['description']) for o in options):
        raise ValueError('special chat markers forbidden in this mechanism diagnostic')
    return [dict(id=body_hash(request),state=request['state'],question=q['instructions'],options=options[i:]+options[:i]) for i in range(len(options))]


def aggregate(rotations,keys):
    if len(rotations)!=len(keys) or any(set(r)!=set(keys) for r in rotations):raise ValueError('rotation coverage differs')
    logits=[sum(r[k] for r in rotations)/len(rotations) for k in keys]
    p=softmax(logits)
    return dict(type='choice',choice=keys[max(range(len(keys)),key=p.__getitem__)],probabilities=dict(zip(keys,p,strict=True)))


def infer(request,model,tokenizer,manifest,kernel,isolation,server_sha256):
    import torch
    import time
    import json
    rows=rotated_rows(request);all_rows=[];normalized=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.inference_mode():
        for row in rows:
            ids,slots,h=encode_prompt(tokenizer,row,4096)
            x=torch.tensor([ids],device='cuda:0');torch.cuda.synchronize();begin=time.perf_counter()
            result=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1)
            selected=result.logits[0,-1,slots].float().cpu().tolist();torch.cuda.synchronize();elapsed=(time.perf_counter()-begin)*1000
            keys=[o['id'] for o in row['options']];p=softmax(selected);maxlog=max(selected);logsum=maxlog+math.log(sum(math.exp(v-maxlog) for v in selected))
            normalized.append(dict(zip(keys,[v-logsum for v in selected],strict=True)))
            all_rows.append(dict(option_ids=keys,option_logits=selected,probabilities=dict(zip(keys,p,strict=True)),
                choice=keys[max(range(len(keys)),key=p.__getitem__)],input_tokens=len(ids),prompt_sha256=h,forward_ms=elapsed))
            del result,x
    answer=aggregate(normalized,[o['id'] for o in rows[0]['options']]);torch.cuda.synchronize()
    return dict(model='qwen3.5-4b',mode='direct',valid_output=True,error=None,answers={'decisive_step':answer},
        single_answer=dict(type='choice',choice=all_rows[0]['choice'],probabilities=all_rows[0]['probabilities']),
        selected_text=json.dumps({'step_id':answer['choice']}),rotations=all_rows,
        prompt_sha256=all_rows[0]['prompt_sha256'],public_request_sha256=body_hash(request),
        usage=dict(input_tokens=all_rows[0]['input_tokens'],generated_tokens=0,conditioned_input_tokens=max(r['input_tokens']+1 for r in all_rows),
            candidate_forwards=len(rows),scored_output_tokens=len(rows)*len(rows),reasoning_budget=0),
        probability_semantics='Uncalibrated cyclic geometric mean of conditional single-token option probabilities.',
        measurement=dict(model_wall_ms=(time.perf_counter()-start)*1000,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,device='cuda',isolation=isolation),
        provenance=dict(model_revision=manifest['revision'],kernel_environment=kernel,server_sha256=server_sha256))
