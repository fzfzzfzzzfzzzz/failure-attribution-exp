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
    manifest=read_json(ROOT/'models/qwen_capacity9b_manifest.json')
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
    metadata=dict(models=[dict(name='qwen3.5-9b',revision=manifest['revision'],device='cuda:0',
        thinking='request-specific direct/think',decoding='bounded reasoning then exact full JSON sequence likelihood including EOS',max_input_tokens=4096,max_new_tokens=1024,
        load_seconds=load_seconds,isolation=isolation,kernel_environment=kernel,
        server_sha256=sha256_file(Path(__file__)),model_manifest=manifest)])

    def predict(request):
        from p5_capacity9b_engine import predict as prefix_predict
        return prefix_predict(request,model,tokenizer,manifest,kernel,isolation,sha256_file(Path(__file__)))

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
