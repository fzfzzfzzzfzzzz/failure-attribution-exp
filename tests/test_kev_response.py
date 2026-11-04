import json
from unittest.mock import patch
import pytest
from fa_exp.models.kev import KevSystemOne


class Response:
    def __init__(self,body):self.data=json.dumps(body).encode()
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):return self.data


def request():
    return dict(state="unit",questions={"decisive_step":dict(type="choice",instructions="unit",criteria={"s0001":"a","s0002":"b"})})


def test_native_choice_and_probabilities_parse():
    body=dict(answers={"decisive_step":dict(type="choice",choice="s0002",probabilities=dict(s0001=.1,s0002=.9))})
    with patch("urllib.request.OpenerDirector.open",return_value=Response(body)) as call:
        assert KevSystemOne().predict(request())==body
        assert call.call_count==1


@pytest.mark.parametrize("choice,probs",[("invalid",dict(s0001=.1,s0002=.9)),("s0001",dict(s0001=.8,s0002=.8)),("s0001",dict(s0001=float("nan"),s0002=.1))])
def test_invalid_output_is_rejected_without_retry(choice,probs):
    body=dict(answers={"decisive_step":dict(type="choice",choice=choice,probabilities=probs)})
    with patch("urllib.request.OpenerDirector.open",return_value=Response(body)) as call:
        with pytest.raises(ValueError):KevSystemOne().predict(request())
        assert call.call_count==1
