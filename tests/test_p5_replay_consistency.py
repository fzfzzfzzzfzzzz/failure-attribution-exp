import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_replay_consistency import qualification,exception_name,normalize_output


def test_self_contained_integer_program():
    assert not qualification('items=[1,2,3]\ndef total(xs):\n return sum(xs)\nprint(total(items))\n')


def test_external_input_and_escapes_are_rejected():
    for code in ['import os\nos.system("true")','print(open("x").read())','print(input())','x=().__class__','x=getattr(str,"format")','f=eval\nprint(f("1"))']:
        assert qualification(code)


def test_numeric_and_representation_scope_is_conservative():
    for code in ['print(1.2)','print(1/2)','print({1,2})','class X: pass']:
        assert qualification(code)


def test_error_and_newline_normalization_are_narrow():
    assert exception_name('Traceback ...\nValueError: wrong\n')=='ValueError'
    assert normalize_output('answer  \r\n')=='answer  '
    assert normalize_output('answer\n')!='answer '
