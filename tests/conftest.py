import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from fa_exp.prompts.build import Encoder


@pytest.fixture
def encoder(tmp_path):
    tok=Tokenizer(WordLevel({"[UNK]":0,"Task":1,"Planner":2,"Worker":3,"2":4,"3":5},unk_token="[UNK]"))
    tok.pre_tokenizer=Whitespace()
    path=tmp_path/"tokenizer.json";tok.save(str(path))
    return Encoder(path)


@pytest.fixture
def trace():
    return dict(trace_id="synthetic-1",dataset="synthetic",subset="unit",task_query="Copy 2 exactly.",steps=[
        dict(step_id="s0001",agent_id="Planner",kind="message",content="Tell Worker to copy 2.",candidate=True),
        dict(step_id="s0002",agent_id="Worker",kind="message",content="Copy 3 instead of 2.",candidate=True),
        dict(step_id="s0003",agent_id="Verifier",kind="message",content="Output 3; task failed.",candidate=True)])
