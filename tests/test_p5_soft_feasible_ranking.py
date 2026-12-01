import sys
from pathlib import Path
from itertools import product
import math
import random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_soft_feasible_ranking import root_costs, costs, choose, METHODS
from p5_repair_chain_dp import counted_roots


def test_unknown_is_neutral_and_success_remains_abstention():
    assert costs({'probabilities':dict(inherit=0.,overwrite=0.,unknown=1.)},'operation')==dict(inherit=-0.,overwrite=-0.)
    assert choose({'no_failure':100.,'s0001':0.},{'s0001':1.})=='unclear'


def test_uncertain_inheritance_can_rank_without_shrinking_set():
    vv=[['yes']*3];oo=[['unknown','inherit']]
    vc=[[dict(yes=0.,no=0.)]*3];oc=[[dict(inherit=0.,overwrite=2.),dict(inherit=0.,overwrite=0.)]]
    result=root_costs(vv,oo,vc,oc,METHODS[0])
    assert result=={'s0001':0.,'s0002':2.}
    assert set(result)==set(counted_roots(vv,oo))
    assert choose(result,dict(s0001=.1,s0002=.9))=='s0001'


def test_cost_dp_matches_exhaustive_paths_for_both_modes():
    rng=random.Random(202611150130)
    for _ in range(30):
        p=2;n=3
        vv=[[rng.choice(['yes','no','unclear']) for _ in range(n)] for _ in range(p)]
        oo=[[rng.choice(['inherit','overwrite','unknown']) for _ in range(n-1)] for _ in range(p)]
        vc=[[{k:rng.random() for k in ('yes','no')} for _ in range(n)] for _ in range(p)]
        oc=[[{k:rng.random() for k in ('inherit','overwrite')} for _ in range(n-1)] for _ in range(p)]
        for mode in METHODS:
            expected={};aggregate=sum if mode==METHODS[0] else max
            for bits in product((0,1),repeat=p*n):
                if any(v!='unclear' and int(v=='yes')!=bits[q*n+t] for q,row in enumerate(vv) for t,v in enumerate(row)):continue
                for ops in product(('inherit','overwrite'),repeat=p*(n-1)):
                    if any(o!='unknown' and o!=ops[q*(n-1)+t] for q,row in enumerate(oo) for t,o in enumerate(row)):continue
                    if any(ops[q*(n-1)+t]=='inherit' and bits[q*n+t]!=bits[q*n+t+1] for q in range(p) for t in range(n-1)):continue
                    roots=[];penalties=[]
                    for q in range(p):
                        root=1 if bits[q*n] else 0
                        penalties.extend(vc[q][t]['yes' if bits[q*n+t] else 'no'] for t in range(n))
                        for t in range(n-1):
                            op=ops[q*(n-1)+t];penalties.append(oc[q][t][op])
                            if op=='overwrite':root=t+2 if bits[q*n+t+1] else 0
                        roots.append(root)
                    root=max(roots);key='no_failure' if root==0 else f's{root:04d}'
                    expected[key]=min(expected.get(key,float('inf')),aggregate(penalties))
            actual=root_costs(vv,oo,vc,oc,mode)
            assert set(actual)==set(expected)==set(counted_roots(vv,oo))
            assert all(math.isclose(actual[k],v,abs_tol=1e-12) for k,v in expected.items())
