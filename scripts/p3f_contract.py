"""All 1181 native training records: token parity, context and target checks."""
import copy
import json
import os
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,PUBLIC,PRIVATE,BASE_REV
from fa_exp.io import read_json,write_json,sha256_file,digest
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',TMPDIR=str(ROOT/'.cache/tmp'))


def main():
    import torch
    from kev.api import SystemOneRequest,to_record
    from kev.data import load_records,materialize,api_request,augment
    from kev.model import encode,fits,load_tokenizer,training_context,SERVE_MAX_STATE,SERVE_MAX_BRANCH
    from kev.train import question_loss
    f=frozen();assert sha256_file(PRIVATE/'train1181.jsonl')==f['train_sha256']
    tok=load_tokenizer('Qwen/Qwen3.5-4B-Base',revision=BASE_REV);context=training_context(8192)
    records=load_records(PRIVATE/'train1181.jsonl');assert [r['_meta']['id'] for r in records]==f['splits']['train']
    for r in records:
        request=read_json(PUBLIC/'train'/f"{r['_meta']['id']}.json");native=materialize(r)
        assert api_request(r)=={k:request[k] for k in ['state','questions']} and fits(native,tok,**context)
        train=encode(tok,native,strict=True,**{k:v for k,v in context.items() if k in ['max_state','max_branch']})
        serve,_=to_record(SystemOneRequest.model_validate(request));serve=encode(tok,serve,max_state=SERVE_MAX_STATE,max_branch=SERVE_MAX_BRANCH,strict=True)
        assert all(train[k]==serve[k] for k in ['ids','seg','pos','opt','decide_idx','opt_idx'])
        assert len(train['ids'])<=8192 and not train['state_truncated']
        changed=copy.deepcopy(r);changed['reference_answer']='PRIVATE_CANARY';changed['_meta']['reason']='PRIVATE_CANARY'
        changed['questions']['decisive_step']['label']=next(reversed(changed['questions']['decisive_step']['criteria']))
        assert encode(tok,materialize(changed),max_state=8192,max_branch=context['max_branch'],strict=True)['ids']==train['ids']
        perm=materialize(augment(r,random.Random(42),p_none=0,p_none_distract=0,p_distract=0))
        q=perm['questions'][0];expected=r['questions']['decisive_step']['target']
        assert {k:v for k,v in zip(q['keys'],q['target']) if v}==expected
        z=torch.linspace(-1,1,len(q['target']),requires_grad=True);loss=question_loss(z,q,'cpu',0.)
        q['label']=(q['label']+1)%len(q['target']);assert torch.equal(loss,question_loss(z,q,'cpu',0.))
        loss.backward();assert torch.isfinite(z.grad).all()
    result=dict(status='passed_all_native_formal_contracts',records=len(records),protocol_hash=digest(f),
        train_serve_tokens_identical=True,labels_not_token_inputs=True,context_drops=0,heldout_labels_read=False)
    write_json(OUT/'native_contract.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
