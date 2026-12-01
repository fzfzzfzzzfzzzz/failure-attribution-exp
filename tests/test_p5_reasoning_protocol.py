import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_reasoning_run import verify
from p2_common import body_hash


def values():
    request=dict(model='qwen3.5-4b:think',state='Public mechanism fixture.',questions={'decisive_step':dict(type='choice',instructions='Choose.',criteria={'a':'One','b':'Two'})})
    plan=dict(qwen_revision='test-revision',source={'serve_qwen_reasoning.py':'source'},budget=4096)
    response=dict(provenance=dict(model_revision='test-revision',server_sha256='source'),public_request_sha256=body_hash(request),
        usage=dict(input_tokens=40,generated_tokens=1024,conditioned_input_tokens=1075),measurement=dict(isolation='landlock_abi_test'),
        mode='think',valid_output=False,answers={'decisive_step':None},selected_text=None)
    return request,plan,response


def test_unfinished_reasoning_is_recorded_without_inventing_a_choice():
    request,plan,response=values();verify(response,request,plan)
    response['answers']['decisive_step']=dict(choice='a')
    with pytest.raises(ValueError,match='invalid reasoning'):verify(response,request,plan)


def test_conditioned_budget_and_mode_are_part_of_the_protocol():
    request,plan,response=values();response['usage']['conditioned_input_tokens']=4097
    with pytest.raises(ValueError,match='budget'):verify(response,request,plan)
    request,plan,response=values();response['mode']='direct'
    with pytest.raises(ValueError,match='mode'):verify(response,request,plan)


def test_valid_sequence_choice_must_match_original_candidates():
    request,plan,response=values();response.update(valid_output=True,selected_text='{"step_id":"b"}')
    response['answers']['decisive_step']=dict(choice='b',probabilities={'a':.2,'b':.8});verify(response,request,plan)
    response['answers']['decisive_step']['probabilities']={'a':.2,'c':.8}
    with pytest.raises(ValueError,match='invalid answer'):verify(response,request,plan)
