import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_instruction_reuse_audit import find_edges


def test_nonlocal_request_claim_is_not_erased_by_intermediate_request():
    nodes={'s0001':'Please find the officeholder prior to any leadership change in May.',
        's0002':'Search the history.','s0003':'Please find the officeholder in June.',
        's0004':'Since you asked for the officeholder prior to any leadership change in May, I used that period.'}
    edges,_=find_edges('Who held the office in June?',nodes)
    assert any(e['source']=='s0001' and e['target']=='s0004' for e in edges)


def test_task_repetition_and_unattributed_reuse_do_not_create_an_edge():
    source='Please find the officeholder prior to any leadership change in May.'
    target='Since you asked for the officeholder prior to any leadership change in May, I used that period.'
    assert not find_edges(source,{'s0001':source,'s0004':target})[0]
    assert not find_edges('Who held office in June?',{'s0001':source,'s0004':'The officeholder prior to any leadership change in May was discussed.'})[0]


def test_correction_cue_blocks_automatic_inheritance_claim():
    nodes={'s0001':'Please use figures prior to any price adjustment in May.',
        's0004':'Since you asked for figures prior to any price adjustment in May, I must reject that mistaken requirement.'}
    edges,rejected=find_edges('Use June figures.',nodes)
    assert not edges and rejected
