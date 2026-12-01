import io
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_reasoning_run_v2 import DiagnosticPredictor


class FakeOpener:
    def __init__(self,answer):self.answer=answer
    def open(self,*args,**kwargs):return io.BytesIO(json.dumps(self.answer).encode())


def request():
    return dict(model='qwen3.5-4b:think',state='Public fixture.',questions={'decisive_step':dict(type='choice',instructions='Choose.',criteria={'a':'One','b':'Two'})})


def test_complete_invalid_response_is_preserved_for_audit():
    answer=dict(valid_output=False,error='reasoning_did_not_finish_within_budget',reasoning_token_ids=[1,2],answers={'decisive_step':None})
    client=DiagnosticPredictor('http://127.0.0.1','/unused');client.opener=FakeOpener(answer)
    assert client.predict(request())==answer


def test_unexpected_server_error_still_stops_the_run():
    client=DiagnosticPredictor('http://127.0.0.1','/unused');client.opener=FakeOpener(dict(error='CUDA out of memory'))
    with pytest.raises(RuntimeError,match='CUDA out of memory'):client.predict(request())
