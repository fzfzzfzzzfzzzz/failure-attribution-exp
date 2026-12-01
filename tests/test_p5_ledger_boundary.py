import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from fa_exp.data.ingest import pro_public
from p5_raw_edges import public_log_entry


def test_ledger_counterpart_and_injection_metadata_never_reach_public_projection():
    sentinel = 'FORBIDDEN_LEDGER_COUNTERPART_93820'
    entry = dict(kind='agent', agent='orchestrator', round=0, position=0, output='Observed changed request.',
                 ledger={'instruction_or_question': sentinel}, progress_ledger={'instruction_or_question': sentinel}, original_output=sentinel, phase=sentinel,
                 mode=sentinel, is_injected=True, tool_actions=[dict(name='open', args={'url': 'https://example.invalid/resource'},
                                                                  progress_ledger=sentinel)])
    row = dict(id='audit_fixture', framework='magentic-one', benchmark='synthetic',
               task=json.dumps(dict(query='Read the public resource.', answer=sentinel)),
               trajectory=json.dumps([dict(kind='progress_ledger', content=sentinel), entry]), ground_truth=sentinel, extras=sentinel)
    public, mapping = pro_public(row)
    assert len(public['steps']) == 1
    assert 'Observed changed request.' in public['steps'][0]['content']
    assert sentinel not in json.dumps(public)
    projected = public_log_entry(entry, public['steps'][0])
    assert sentinel not in json.dumps(projected)
    assert projected['calls'][0]['args']['url'] == 'https://example.invalid/resource'


def test_replayed_turn_metadata_is_not_observable_content():
    sentinel = 'FORBIDDEN_REPLAY_MODE_61927'
    turn = dict(agent_id='reader', position=0, output='Observed answer.', mode=sentinel, phase=sentinel,
                original_content=sentinel, is_injected=True)
    row = dict(id='audit_fixture', framework='dylan', benchmark='synthetic', task=dict(query='Read the record.'),
               trajectory=[dict(kind='round', round=0, turns=[turn])])
    public, _ = pro_public(row)
    assert 'Observed answer.' in public['steps'][0]['content']
    assert sentinel not in json.dumps(public)
