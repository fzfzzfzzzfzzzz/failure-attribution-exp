import importlib.util
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from p2_common import JsonChoiceGrammar,decode_step,qwen_prompt,public_parts,public_actor


class CharacterTokenizer:
    eos_token_id=0
    def encode(self,text,**kwargs):return [ord(c) for c in text]
    def apply_chat_template(self,messages,**kwargs):
        assert kwargs['enable_thinking'] is False
        return '<user>'+messages[0]['content']+'</user><assistant><think></think>'


def request():
    return dict(model='kev-4b',state='Task: copy 2. s0001 Planner says 2; s0002 Worker says 3.',
        questions={'decisive_step':dict(type='choice',instructions='Choose earliest decisive error.',
            criteria={'s0001':'Planner says 2','s0002':'Worker says 3'})})


def test_finite_grammar_can_generate_every_candidate_and_nothing_else():
    tokenizer=CharacterTokenizer();grammar=JsonChoiceGrammar(tokenizer,['s0001','s0020'],max_new_tokens=40)
    leaves=[]
    def visit(node,path):
        if not node:leaves.append(path);return
        for token,child in node.items():
            assert token in grammar.allowed(path)
            visit(child,path+[token])
    visit(grammar.trie,[])
    assert {decode_step(''.join(chr(i) for i in p[:-1]),grammar.paths) for p in leaves}=={'s0001','s0020'}
    assert all(p[-1]==tokenizer.eos_token_id for p in leaves)
    with pytest.raises(ValueError):grammar.allowed([999999])


def test_qwen_never_silently_cuts_public_evidence_for_chat_budget():
    r=request();before=json.dumps(r)
    prompt,ids=qwen_prompt(r,CharacterTokenizer(),8192)
    assert r['state'] in prompt and all(v in prompt for v in r['questions']['decisive_step']['criteria'].values())
    assert json.dumps(r)==before
    with pytest.raises(ValueError,match='exceeds budget'):qwen_prompt(r,CharacterTokenizer(),10)


def test_p2_rejects_private_fields_and_out_of_candidate_answers():
    for key in ['ground_truth','reference_answer','extras','private_labels']:
        r=request();r[key]='PRIVATE_CANARY'
        with pytest.raises(ValueError):public_parts(r)
    for text in ['{"step_id":"s9999"}','{"step_id":"s0001","reason":"x"}','not json']:
        with pytest.raises((ValueError,json.JSONDecodeError)):decode_step(text,{'s0001':'x'})


def test_public_sender_rule_does_not_assign_routing_receiver():
    assert public_actor('Orchestrator (thought)')==public_actor('Orchestrator (-> WebSurfer)')=='Orchestrator'
    assert public_actor('WebSurfer')=='WebSurfer'
    assert public_actor('Other (-> WebSurfer)')=='Other (-> WebSurfer)'
