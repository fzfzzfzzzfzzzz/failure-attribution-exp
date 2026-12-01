"""One sampled thought, complete JSON likelihood readouts at predeclared budgets."""
import hashlib
import math
import time
from p2_common import JsonChoiceGrammar,public_parts,body_hash
from p5_reasoning_prompt import qwen_prompt,MODES
from p5_reasoning_sampling import sampler_seed,presence_penalty
from p5_prefix_readout import EARLY_STOP,CHECKPOINTS,closed_prefix


def predict(request,model,tokenizer,manifest,kernel,isolation,server_sha256):
    import torch
    from transformers import GenerationConfig,LogitsProcessorList,StoppingCriteriaList,StoppingCriteria
    question=public_parts(request);prompt,ids=qwen_prompt(request,tokenizer)
    grammar=JsonChoiceGrammar(tokenizer,list(question['criteria']),max_new_tokens=32)
    thinking=MODES[request['model']];n=len(ids);thought=[];readouts={};timepoints={}
    end=tokenizer.convert_tokens_to_ids('</think>');eos=tokenizer.eos_token_id
    if tokenizer.convert_ids_to_tokens(end)!='</think>':raise ValueError('thinking stop token missing')
    closing=tokenizer.encode(EARLY_STOP,add_special_tokens=False);separator=tokenizer.encode('\n\n',add_special_tokens=False)
    longest=max(map(len,grammar.paths.values()));allowed=min(1024,4096-n-longest-max(len(closing),len(separator)))
    if thinking and allowed!=1024:raise ValueError('full declared thought plus closing does not fit')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();generation_ms=0
    def score(context,details):
        if len(context)+longest>4096:raise ValueError('conditioned sequence exceeds budget')
        torch.cuda.synchronize();started=time.perf_counter();totals={};tokens={}
        for candidate,path in grammar.paths.items():
            tensor=torch.tensor([context+path],device='cuda:0')
            out=model(input_ids=tensor,attention_mask=torch.ones_like(tensor),use_cache=False,logits_to_keep=len(path)+1)
            tail=out.logits[0,-len(path)-1:-1].float();targets=torch.tensor(path,device='cuda:0')
            values=(tail.gather(-1,targets[:,None]).squeeze(-1)-torch.logsumexp(tail,dim=-1)).cpu().tolist()
            tokens[candidate]=values;totals[candidate]=sum(values);del out,tail,tensor,targets
        torch.cuda.synchronize();elapsed=(time.perf_counter()-started)*1000
        maximum=max(totals.values());mass={k:math.exp(v-maximum) for k,v in totals.items()};norm=sum(mass.values())
        best=max(totals,key=totals.get)
        return dict(answer=dict(type='choice',choice=best,probabilities={k:v/norm for k,v in mass.items()}),
            selected_text=tokenizer.decode(grammar.paths[best],skip_special_tokens=True),candidate_log_likelihoods=totals,
            candidate_token_logprobs=tokens,conditioned_input_tokens=len(context)+longest,readout_ms=elapsed,**details)
    with torch.inference_mode():
        if thinking:
            class Clock(StoppingCriteria):
                def __call__(self,input_ids,scores,**kwargs):
                    count=input_ids.shape[-1]-n
                    if count in CHECKPOINTS:
                        torch.cuda.synchronize();timepoints[str(count)]=(time.perf_counter()-start)*1000
                    return False
            torch.manual_seed(sampler_seed(request));tensor=torch.tensor([ids],device='cuda:0')
            config=GenerationConfig(do_sample=True,temperature=1.,top_p=.95,top_k=20,repetition_penalty=1.,num_beams=1,
                max_new_tokens=allowed,use_cache=True,eos_token_id=[end,eos],pad_token_id=tokenizer.pad_token_id or eos)
            output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),generation_config=config,
                logits_processor=LogitsProcessorList([presence_penalty(n,1.5)]),stopping_criteria=StoppingCriteriaList([Clock()]),max_time=120,logits_to_keep=1)
            thought=output[0,n:].tolist();del output,tensor;torch.cuda.synchronize();generation_ms=(time.perf_counter()-start)*1000
            if len(thought)<allowed and (not thought or thought[-1] not in (end,eos)):
                return dict(model='qwen3.5-4b',mode='think',valid_output=False,error='reasoning_did_not_finish_within_budget',
                    answers={'decisive_step':None},selected_text=None,readouts={},
                    reasoning_text=tokenizer.decode(thought,skip_special_tokens=False),reasoning_token_ids=thought,
                    usage=dict(input_tokens=n,generated_tokens=len(thought),conditioned_input_tokens=n+len(thought)+len(closing)+longest,
                        scored_output_tokens=0,candidate_forwards=0,reasoning_budget=1024),
                    public_request_sha256=body_hash(request),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    measurement=dict(model_wall_ms=generation_ms,generation_ms=generation_ms,unique_readout_ms=0,
                        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
                        device='cuda',isolation=isolation),
                    provenance=dict(model_revision=manifest['revision'],kernel_environment=kernel,server_sha256=server_sha256))
            cache={}
            for budget in CHECKPOINTS:
                context,detail=closed_prefix(ids,thought,budget,end,eos,closing,separator);key=tuple(context)
                if key not in cache:cache[key]=score(context,detail)
                readouts[str(budget)]=dict(cache[key],generation_to_checkpoint_ms=0 if budget==0 else timepoints.get(str(budget),generation_ms),reused_readout=key in [tuple(closed_prefix(ids,thought,b,end,eos,closing,separator)[0]) for b in CHECKPOINTS if b<budget])
            primary=readouts['1024'];unique=list(cache.values())
        else:primary=score(ids,dict(ending='direct',thought_tokens=0));unique=[primary]
    torch.cuda.synchronize();wall=(time.perf_counter()-start)*1000
    return dict(model='qwen3.5-4b',mode='think' if thinking else 'direct',valid_output=True,error=None,
        answers={'decisive_step':primary['answer']},selected_text=primary['selected_text'],
        candidate_log_likelihoods=primary['candidate_log_likelihoods'],candidate_token_logprobs=primary['candidate_token_logprobs'],
        reasoning_text=tokenizer.decode(thought,skip_special_tokens=False),reasoning_token_ids=thought,readouts=readouts,
        sampling=dict(seed=sampler_seed(request),temperature=1.,top_p=.95,top_k=20,presence_penalty=1.5) if thinking else None,
        usage=dict(input_tokens=n,generated_tokens=len(thought),conditioned_input_tokens=primary['conditioned_input_tokens'],
            scored_output_tokens=sum(map(len,grammar.paths.values()))*len(unique),candidate_forwards=len(grammar.paths)*len(unique),reasoning_budget=1024 if thinking else 0),
        probability_semantics='Softmax of candidate JSON sequence conditional likelihood; not calibrated correctness.',
        public_request_sha256=body_hash(request),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        measurement=dict(model_wall_ms=wall,generation_ms=generation_ms,unique_readout_ms=sum(r['readout_ms'] for r in unique),
            peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,
            device='cuda',isolation=isolation),
        provenance=dict(model_revision=manifest['revision'],kernel_environment=kernel,server_sha256=server_sha256))
