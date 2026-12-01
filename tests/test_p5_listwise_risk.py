import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_listwise_risk_operator import distribution,loss_gradient_hessian,fit,predict,choose


def test_gradient_and_hessian_match_finite_differences():
    groups=[(np.array([[1.,2.],[1.,-1.]]),np.array([1.,0.,0.])),
            (np.array([[1.,.5]]),np.array([0.,1.]))]
    beta=np.array([.2,-.3]);_,gradient,hessian=loss_gradient_hessian(beta,groups,.1);eps=1e-5
    for j in range(2):
        d=np.eye(2)[j]*eps
        plus=loss_gradient_hessian(beta+d,groups,.1);minus=loss_gradient_hessian(beta-d,groups,.1)
        assert np.allclose((plus[0]-minus[0])/(2*eps),gradient[j],atol=1e-7)
        assert np.allclose((plus[1]-minus[1])/(2*eps),hessian[:,j],atol=1e-7)


def test_outside_abstention_and_ties_preserve_base():
    assert choose(['a','b'],[.2,.1,.7],'a')=='a'
    assert choose(['a','b'],[.4,.4,.2],'a')=='a'
    assert choose(['a','b'],[.1,.7,.2],'a')=='b'
    assert np.isfinite(distribution([1000,-1000])).all()


def test_fitting_supports_outside_gold_and_candidate_permutation():
    groups=[dict(x=[[1.],[-1.]],y=[1.,0.,0.]),dict(x=[[-2.],[-1.]],y=[0.,0.,1.])]
    model=fit(groups,.1);p=predict(model,[[1.],[-1.]])
    q=predict(model,[[-1.],[1.]])
    assert abs(sum(p)-1)<1e-12
    assert np.allclose(p,[q[1],q[0],q[2]])
    assert p[0]>p[1]
