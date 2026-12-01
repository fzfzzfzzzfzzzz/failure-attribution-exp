"""Budgeted reasoning followed by complete candidate sequence scoring."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from http.server import BaseHTTPRequestHandler,HTTPServer
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='8',TMPDIR=str(ROOT/'.cache/tmp'))
(ROOT/'.cache/tmp').mkdir(parents=True,exist_ok=True)
from fa_exp.io import read_json,sha256_file
from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
from p2_common import public_parts,JsonChoiceGrammar,decode_step,body_hash
from p5_reasoning_prompt import qwen_prompt, MODES
from p5_reasoning_sampling import sampler_seed, presence_penalty


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8010);args=parser.parse_args()
    manifest=read_json(ROOT/'models/qwen_p2_manifest.json')
    model_path=ROOT/manifest['path']
    for f in manifest['files']:assert sha256_file(model_path/f['file'])==f['sha256'],f['file']
    install_audit_guard(ROOT,allow_subprocess=True)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'.cache',ROOT/'models'],required=True)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig,LogitsProcessorList
    torch.manual_seed(42);torch.set_num_threads(8)
    assert torch.cuda.device_count()==1,'exactly one visible GPU required'
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    started=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda:0')
    load_seconds=time.perf_counter()-started
    kernel=dict(packages={k:importlib.metadata.version(k) for k in ['torch','transformers','tokenizers','peft','triton']},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),attention='sdpa',dtype='bfloat16',
        flash_linear_attention_available=importlib.util.find_spec('fla') is not None,
        causal_conv1d_available=importlib.util.find_spec('causal_conv1d') is not None,
        model_class=type(model).__name__,cuda_graphs=False,prefix_cache=False,concurrency=1)
    metadata=dict(models=[dict(name='qwen3.5-4b',revision=manifest['revision'],device='cuda:0',
        thinking='request-specific direct/think',decoding='bounded reasoning then exact full JSON sequence likelihood including EOS',max_input_tokens=4096,max_new_tokens=1024,
        load_seconds=load_seconds,isolation=isolation,kernel_environment=kernel,
        server_sha256=sha256_file(Path(__file__)),model_manifest=manifest)])

    def predict(request):
        q=public_parts(request);prompt,ids=qwen_prompt(request,tokenizer)
        grammar=JsonChoiceGrammar(tokenizer,list(q['criteria']),max_new_tokens=32)
        n=len(ids);reason_ids=[];thinking=MODES[request['model']];valid=True;error=None
        end_think=tokenizer.convert_tokens_to_ids('</think>')
        if tokenizer.convert_ids_to_tokens(end_think)!='</think>':raise ValueError('thinking stop token missing')
        separator=tokenizer.encode('\n\n',add_special_tokens=False)
        max_candidate=max(map(len,grammar.paths.values()))
        allowed_reasoning=min(1024,4096-n-max_candidate-len(separator))
        totals={};per_token={};context=ids
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        with torch.inference_mode():
            if thinking:
                if allowed_reasoning<=0:valid=False;error='no_reasoning_budget'
                else:
                    tensor=torch.tensor([ids],device='cuda:0')
                    torch.manual_seed(sampler_seed(request))
                    config=GenerationConfig(do_sample=True,temperature=1.0,top_p=0.95,top_k=20,repetition_penalty=1.0,num_beams=1,max_new_tokens=allowed_reasoning,use_cache=True,
                        eos_token_id=[end_think,tokenizer.eos_token_id],pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                    generated=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),generation_config=config,logits_processor=LogitsProcessorList([presence_penalty(n,1.5)]),max_time=120,logits_to_keep=1)
                    reason_ids=generated[0,n:].tolist();del generated,tensor
                    if not reason_ids or reason_ids[-1]!=end_think:valid=False;error='reasoning_did_not_finish_within_budget'
                    context=ids+reason_ids+separator
            if valid:
                for candidate,path in grammar.paths.items():
                    if len(context)+len(path)>4096:raise ValueError('conditioned sequence exceeds total input budget')
                    tensor=torch.tensor([context+path],device='cuda:0')
                    out=model(input_ids=tensor,attention_mask=torch.ones_like(tensor),use_cache=False,logits_to_keep=len(path)+1)
                    tail=out.logits[0,-len(path)-1:-1].float();targets=torch.tensor(path,device='cuda:0')
                    values=(tail.gather(-1,targets[:,None]).squeeze(-1)-torch.logsumexp(tail,dim=-1)).cpu().tolist()
                    per_token[candidate]=values;totals[candidate]=sum(values);del out,tail,tensor,targets
        torch.cuda.synchronize();wall_ms=(time.perf_counter()-started)*1000
        allocated=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20
        answer=None;selected_text=None
        if valid:
            import math
            best=max(totals,key=totals.get);maximum=max(totals.values());mass={k:math.exp(v-maximum) for k,v in totals.items()};normalizer=sum(mass.values())
            answer=dict(type='choice',choice=best,probabilities={k:v/normalizer for k,v in mass.items()})
            selected_text=tokenizer.decode(grammar.paths[best],skip_special_tokens=True)
        return dict(sampling=dict(seed=sampler_seed(request),temperature=1.0,top_p=.95,top_k=20,presence_penalty=1.5,penalty_scope='unique current generated tokens only') if thinking else None,model='qwen3.5-4b',mode='think' if thinking else 'direct',valid_output=valid,error=error,
            answers={'decisive_step':answer},reasoning_text=tokenizer.decode(reason_ids,skip_special_tokens=False),reasoning_token_ids=reason_ids,
            selected_text=selected_text,candidate_log_likelihoods=totals,candidate_token_logprobs=per_token,
            usage=dict(input_tokens=n,generated_tokens=len(reason_ids),conditioned_input_tokens=len(context)+max_candidate if valid else len(context),
                scored_output_tokens=sum(map(len,grammar.paths.values())) if valid else 0,candidate_forwards=len(totals),reasoning_budget=allowed_reasoning if thinking else 0),
            probability_semantics='Softmax of full candidate sequence conditional log likelihoods; not calibrated correctness probabilities.',
            prompt_sha256=__import__('hashlib').sha256(prompt.encode()).hexdigest(),public_request_sha256=body_hash(request),
            measurement=dict(model_wall_ms=wall_ms,peak_vram_mb=allocated,peak_reserved_mb=reserved,device='cuda',isolation=isolation),
            provenance=dict(model_revision=manifest['revision'],kernel_environment=kernel,server_sha256=sha256_file(Path(__file__))))

    class Handler(BaseHTTPRequestHandler):
        def write(self,status,value):
            data=json.dumps(value,ensure_ascii=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path=='/v1/models':self.write(200,metadata)
            else:self.write(404,{'error':'not found'})
        def do_POST(self):
            if self.path!='/v1/p2/qwen':self.write(404,{'error':'not found'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<2_000_000:raise ValueError('invalid body length')
                result=predict(json.loads(self.rfile.read(size)))
            except Exception as e:
                import traceback
                traceback.print_exc();self.write(500,{'error':f'{type(e).__name__}: {e}'});return
            self.write(200,result)
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
    with HTTPServer(('127.0.0.1',args.port),Handler) as server:
        print('Qwen P2 ready',json.dumps({k:v for k,v in metadata['models'][0].items() if k!='model_manifest'}),flush=True)
        server.serve_forever()


if __name__=='__main__':main()
