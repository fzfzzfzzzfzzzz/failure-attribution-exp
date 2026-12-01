import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from p5_native_pairing_score_v2 import bundle_index, match_bundle


def test_identical_content_keeps_distinct_occurrences():
    first = dict(case_ids=['episode1_value', 'episode1_span'], request_sha256='same')
    second = dict(case_ids=['episode2_value', 'episode2_span'], request_sha256='same')
    indexed = bundle_index([first, second])
    assert match_bundle(indexed, first) == first
    assert match_bundle(indexed, second) == second
    with pytest.raises(KeyError):
        match_bundle(indexed, dict(case_ids=list(reversed(first['case_ids'])), request_sha256='same'))
    with pytest.raises(ValueError):
        match_bundle(indexed, dict(case_ids=first['case_ids'], request_sha256='different'))


def test_duplicate_occurrence_is_rejected():
    row = dict(case_ids=['episode1_value'], request_sha256='same')
    with pytest.raises(ValueError):
        bundle_index([row, row])
