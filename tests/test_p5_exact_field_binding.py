import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_exact_field_binding import exact_binding
from p5_operation_span_parser import operation_spans


def test_unique_field_span_with_explicit_operation():
    body='I set line endings to CRLF; I kept the preceding compression level as 9.'
    spans=operation_spans(body)
    assert exact_binding('line endings',spans)['choice']=='overwrite'
    assert exact_binding('compression level',spans)['choice']=='inherit'


def test_missing_or_ambiguous_field_does_not_get_matched_by_substring():
    body='I set unused_config to 1; I kept active_config as 0.'
    assert exact_binding('config',operation_spans(body))['choice']=='unknown'
    body='I set config to 1; I kept config as 1.'
    assert exact_binding('config',operation_spans(body))['choice']=='unknown'


def test_negated_target_in_single_kind_span_is_not_promoted():
    body='I did not set config but set another field.'
    assert exact_binding('config',operation_spans(body))['choice']=='unknown'
