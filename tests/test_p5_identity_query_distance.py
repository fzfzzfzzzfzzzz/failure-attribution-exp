from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_identity_query_distance import exact_policy,distance_pick,simulate


def test_exact_tree_preserves_distinct_redundant_queries_for_error_correction():
    answers=[(False,False,False),(True,True,True)];sources=[0,1]
    policy,meta=exact_policy([0,1],answers,sources,1)
    assert meta['optimal_worst_queries']==3
    for truth in (0,1):
        for at in (0,1,2):assert simulate([0,1],answers,sources,truth,policy,at)['correctly_unique']


def test_separation_prefers_a_different_source_fact_over_constant_fact():
    answers=[(False,False),(False,True)]
    assert distance_pick([0,1],{0:0,1:0},answers,[0,1],[0,1],1)==1
