import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_transport_operator import transition,diffusion,observation_matrix,inversion,choose


def test_diamond_flow_conserves_mass_instead_of_duplicating_the_shared_sink():
    nodes=['a','b','c','d']
    edges=[dict(source=s,target=t,accepted=True) for s,t in [('a','b'),('a','c'),('b','d'),('c','d')]]
    p=transition(nodes,edges)
    assert np.allclose(p.sum(axis=0),1)
    assert np.allclose(p@p@np.array([1.,0,0,0]),[0,0,0,1])
    assert np.allclose(diffusion(p,.5,4).sum(axis=0),1)


def test_exact_generated_chain_can_be_inverted_with_known_operator():
    nodes=['a','b','c']
    edges=[dict(source='a',target='b',accepted=True),dict(source='b',target='c',accepted=True)]
    kernel=diffusion(transition(nodes,edges),.5,2)
    a=observation_matrix(kernel,nodes,nodes,nodes)
    truth=np.array([.8,.15,.05]);observed=a@truth
    q,info=inversion(a,observed,np.array([.3,.3,.4]),0)
    assert info['converged']
    assert np.allclose(q,truth,atol=1e-6)
    assert info['final_loss']<info['initial_loss']


def test_identical_columns_do_not_fabricate_identifiable_sources():
    a=np.array([[.7,.7],[.3,.3]])
    prior=np.array([.4,.6]);q,info=inversion(a,np.array([.7,.3]),prior,0)
    assert np.allclose(q,prior)
    assert choose(['a','b'],q,'b')=='b'


def test_zero_diffusion_and_invalid_solver_keep_original_choice():
    nodes=['a','b'];p=transition(nodes,[dict(source='a',target='b',accepted=True)])
    a=observation_matrix(diffusion(p,0,1),nodes,nodes,nodes)
    prior=np.array([.4,.6]);q,info=inversion(a,prior,prior,1)
    assert np.allclose(q,prior,atol=1e-6)
    assert choose(nodes,q,'b')=='b'
    assert choose(nodes,np.array([.9,.1]),'b',valid=False)=='b'
