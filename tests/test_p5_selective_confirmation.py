import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fa_exp.io import read_json
from p5_selective_confirmation import AUTHOR, VARIANTS, labels_for, render, operations
from p5_selective_ownership import replay


def test_declared_intervention_labels_and_true_query_recovery():
    expected=dict(source1='s0001',source2='s0002',source3='s0003',source4='s0004',reset2='s0002',reset4='s0004',unknown='unclear',success='unclear')
    for variant in VARIANTS:
        label=labels_for(variant)
        assert label['source']==expected[variant]
        states=[['unclear' if h is None else 'yes' if h[q] else 'no' for h in label['history']] for q in range(3)]
        owned=[['unknown' if op is None else 'inherit' if op[q] is None else 'overwrite' for op in operations(variant)[1:]] for q in range(3)]
        result=replay(states,owned,{'s0001':.7,'s0002':.1,'s0003':.1,'s0004':.1,'unclear':0.},'source_selective','test')
        assert result['choice']==expected[variant]


def test_public_operation_rendering_has_exact_fields_and_no_label_text():
    for row in read_json(AUTHOR):
        for variant in VARIANTS:
            bodies=render(row,variant)
            assert len(bodies)==4
            for body in bodies[:3] if variant=='unknown' else bodies:
                assert all(body.count(field['field'])==1 for field in row['fields'])
                assert 'source' not in body and 'violation' not in body
