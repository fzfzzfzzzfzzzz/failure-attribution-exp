"""CPU-only native training/serving token parity and soft-label checks."""
import copy
import json
import os
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(ROOT/'.cache/tmp'),CUDA_VISIBLE_DEVICES='')
(ROOT/'.cache/tmp').mkdir(parents=True,exist_ok=True)
from fa_exp.io import read_json,write_json,sha256_file,digest


def main():
    import torch
    from kev.api import SystemOneRequest,to_record
    from kev.data import load_records,materialize,api_request,augment
    from kev.model import encode,fits,load_tokenizer,training_context,SERVE_MAX_STATE,SERVE_MAX_BRANCH
    from kev.train import question_loss
    freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json')
    tok=load_tokenizer('Qwen/Qwen3.5-4B-Base',revision='1001bb4d826a52d1f399e183466143f4da7b741b')
    context=training_context(8192);record_counts={};multi=0
    for filename,ids in [('train128.jsonl',freeze['train_ids']),('smoke8.jsonl',freeze['smoke_ids'])]:
        records=load_records(ROOT/'data/private_labels/p3_pilot'/filename)
        assert len(records)==len(ids) and {r['_meta']['id'] for r in records}==set(ids)
        for record in records:
            source=read_json(ROOT/f"data/processed/p3_pilot/pilot_train/{record['_meta']['id']}.json")
            clean=api_request(record)
            assert clean=={k:source[k] for k in ['state','questions']}
            native=materialize(record);assert fits(native,tok,**context)
            trained=encode(tok,native,max_state=context['max_state'],max_branch=context['max_branch'],strict=True)
            serving,_=to_record(SystemOneRequest.model_validate(source))
            public=encode(tok,serving,max_state=SERVE_MAX_STATE,max_branch=SERVE_MAX_BRANCH,strict=True)
            assert all(trained[k]==public[k] for k in ['ids','seg','pos','opt','decide_idx','opt_idx'])
            assert len(trained['ids'])<=8192 and not trained['state_truncated']
            for perm_seed in [42,43]:
                augmented=augment(record,random.Random(perm_seed),p_none=0,p_none_distract=0,p_distract=0)
                q=augmented['questions']['decisive_step'];original=record['questions']['decisive_step']
                assert q['target']==original['target'] and set(q['criteria'])==set(original['criteria'])
                mat=materialize(augmented);target=mat['questions'][0]['target']
                assert abs(sum(target)-1)<1e-8
                expected=record['questions']['decisive_step']['target']
                assert {k:v for k,v in zip(mat['questions'][0]['keys'],target) if v}==expected
            mutated=copy.deepcopy(record)
            mutated['_meta']['annotator_reason']='PRIVATE_REASON_CANARY'
            mutated['reference_answer']='REFERENCE_ANSWER_CANARY'
            mutated['questions']['decisive_step']['label']=next(reversed(mutated['questions']['decisive_step']['criteria']))
            private=materialize(mutated)
            same=encode(tok,private,max_state=context['max_state'],max_branch=context['max_branch'],strict=True)
            assert same['ids']==trained['ids'] and 'CANARY' not in tok.decode(same['ids'])
            logits=torch.linspace(-1,1,len(native['questions'][0]['target']),requires_grad=True)
            q=copy.deepcopy(native['questions'][0]);one=question_loss(logits,q,'cpu',0.)
            q['label']=(q['label']+1)%len(q['target']);two=question_loss(logits,q,'cpu',0.)
            assert torch.equal(one,two),'scalar schema anchor changed the soft-target loss'
            one.backward();assert torch.isfinite(logits.grad).all()
            if filename=='train128.jsonl':multi+=len(expected)>1
        record_counts[filename]=len(records)
    result=dict(status='passed_native_contract_cpu',counts=record_counts,multi_positive_pilot_records=multi,
        identical_train_and_serve_input_tokens=True,private_fields_and_label_not_in_token_input=True,
        native_soft_target_loss_uses_all_positives=True,native_context_admission_no_drops=True,
        augmentation_changes_order_only=True,model_forward_or_gpu_training_executed=False,
        freeze_hash=digest(freeze),training_context=context)
    write_json(ROOT/'results/p3_pilot/native_contract.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
