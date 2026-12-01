import math
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_slot_control import rotated_rows,aggregate


def test_rotations_keep_descriptions_and_cover_every_slot():
    req=dict(model='qwen3.5-4b:direct',state='Evidence',questions={'decisive_step':dict(type='choice',instructions='Criterion',criteria={'x':'X','y':'Y','z':'Z'})})
    rows=rotated_rows(req)
    assert all(r['state']=='Evidence' and r['question']=='Criterion' for r in rows)
    for i in range(3):assert {r['options'][i]['id'] for r in rows}=={'x','y','z'}
    assert all(o['description']==o['id'].upper() for r in rows for o in r['options'])


def test_geometric_rotation_cancels_additive_position_bias():
    keys=['x','y','z'];values={'x':1.,'y':3.,'z':2.};bias=[5.,0.,-2.];rotations=[]
    for i in range(3):
        ordered=keys[i:]+keys[:i];logits={k:values[k]+bias[j] for j,k in enumerate(ordered)}
        norm=math.log(sum(math.exp(v) for v in logits.values()))
        rotations.append({k:v-norm for k,v in logits.items()})
    result=aggregate(rotations,keys)
    assert result['choice']=='y'
    total=sum(math.exp(v) for v in values.values())
    for k,v in values.items():assert result['probabilities'][k]==pytest.approx(math.exp(v)/total)
