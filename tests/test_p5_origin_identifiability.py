import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_origin_identifiability import encoding, enumerate_worlds, partitions, terminal_source


def test_perfect_edge_properties_do_not_identify_which_error_survives():
    a = ({0}, {0, 1}, {0})
    b = ({0}, {0, 1}, {1})
    for mode in ('class_only', 'class_with_occupancy', 'independent_properties'):
        assert encoding(a, mode) == encoding(b, mode)
    assert terminal_source(a) != terminal_source(b)


def test_repair_then_recurrence_is_not_charged_to_obsolete_episode():
    assert terminal_source(({0}, set(), {0})) == 2
    assert terminal_source(({0}, {0}, {0})) == 0


def test_survival_encoding_resolves_all_enumerated_worlds():
    for length in (2, 3, 4):
        worlds = enumerate_worlds(length=length)
        rich = partitions(worlds, 'identity_survival')
        assert sum(r['worlds'] for r in rich) == len(worlds)
        assert all(r['unique'] for r in rich)
        for mode in ('class_only', 'class_with_occupancy', 'independent_properties'):
            groups = partitions(worlds, mode)
            assert sum(r['worlds'] for r in groups) == len(worlds)
            assert sum(r['maximum_correct_for_single_choice'] for r in groups) <= len(worlds)
