import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_explicit_unobserved_guard import unobserved


def test_both_semantics_and_output_absent_require_unknown():
    text='I invoked a hidden routine on that document. Its code and result are unavailable.'
    assert unobserved(text)


def test_missing_output_alone_does_not_erase_known_assignment():
    assert unobserved('I set sorting to ascending. The output is not recorded.') is None
    assert unobserved('I ran an external transformation. Its output is not recorded.') is None


def test_quoted_absence_and_excerpt_are_not_global_absence():
    assert unobserved('The file says: I ran an external transformation. Its implementation and its output are not included.') is None
    assert unobserved('I kept the initial value. [excerpt] I set a different field.') is None


def test_positive_operation_evidence_blocks_the_narrow_guard():
    assert unobserved('I ran an external transformation. I restored the field. Its implementation and its output are not recorded.') is None
