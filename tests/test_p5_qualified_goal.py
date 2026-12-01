import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_qualified_goal import conditions


def test_month_year_is_single_exact_span():
    task='Find the first officeholder in April of 1977.'
    result=conditions(task)
    assert [r['text'] for r in result]==['first','April of 1977']
    assert all(task[r['start']:r['end']]==r['text'] for r in result)


def test_identifiers_not_recounted_as_numbers():
    assert [r['text'] for r in conditions('Find entry number 1090695 in Season 5.')]==['entry number 1090695','Season 5']


def test_project_format_wrapper_not_a_delegation_constraint():
    assert conditions('Look up a lake.\n\nProvide a concise answer prefixed with "FINAL ANSWER:"')==[]
