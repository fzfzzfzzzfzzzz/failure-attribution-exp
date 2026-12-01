"""Standard conditional softmax with an explicit outside-candidate abstention state."""
import numpy as np


def distribution(logits):
    values=np.append(np.asarray(logits,dtype=float),0.0)
    values-=values.max();p=np.exp(values);return p/p.sum()


def loss_gradient_hessian(beta,groups,l2):
    loss=.5*l2*float(beta[1:]@beta[1:]);gradient=np.r_[0.,l2*beta[1:]]
    hessian=np.diag(np.r_[0.,np.full(len(beta)-1,l2)])
    for x,y in groups:
        logits=x@beta;p=distribution(logits);all_logits=np.append(logits,0.)
        high=all_logits.max();logz=high+np.log(np.exp(all_logits-high).sum())
        weight=1/len(groups);loss+=weight*(logz-float(y@all_logits))
        gradient+=weight*(x.T@(p[:-1]-y[:-1]))
        hessian+=weight*(x.T@((np.diag(p[:-1])-np.outer(p[:-1],p[:-1]))@x))
    return float(loss),gradient,hessian


def fit(groups,l2,max_iterations=200,tolerance=1e-8):
    if not groups:raise ValueError('empty fitting set')
    arrays=[np.asarray(g['x'],dtype=float) for g in groups]
    weights=np.concatenate([np.full(len(x),1/(len(arrays)*len(x))) for x in arrays])
    allx=np.concatenate(arrays);mean=np.sum(allx*weights[:,None],axis=0)
    scale=np.sqrt(np.sum((allx-mean)**2*weights[:,None],axis=0));scale[scale<1e-10]=1.
    prepared=[]
    for x,g in zip(arrays,groups,strict=True):
        y=np.asarray(g['y'],dtype=float)
        if y.shape!=(len(x)+1,) or np.any(y<0) or abs(y.sum()-1)>1e-12 or not np.isfinite(x).all():raise ValueError('invalid conditional training group')
        prepared.append((np.column_stack((np.ones(len(x)),(x-mean)/scale)),y))
    beta=np.zeros(allx.shape[1]+1);converged=False
    for i in range(max_iterations):
        value,grad,hessian=loss_gradient_hessian(beta,prepared,l2)
        if np.max(np.abs(grad))<=tolerance:converged=True;break
        direction=np.linalg.solve(hessian+np.eye(len(beta))*1e-10,grad);step=1.
        while step>1e-12 and loss_gradient_hessian(beta-step*direction,prepared,l2)[0]>value-1e-4*step*float(grad@direction):step*=.5
        if step<=1e-12:raise RuntimeError('conditional softmax line search failed')
        beta-=step*direction
    if not converged:raise RuntimeError('conditional softmax did not converge')
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=beta.tolist(),l2=l2,iterations=i,objective=value,converged=True)


def predict(model,x):
    xx=np.asarray(x,dtype=float)
    z=np.column_stack((np.ones(len(xx)),(xx-np.asarray(model['mean']))/np.asarray(model['scale'])))
    return distribution(z@np.asarray(model['coefficients'])).tolist()


def choose(pool,probabilities,base):
    if probabilities is None:return base
    if len(probabilities)!=len(pool)+1 or base not in pool:raise ValueError('conditional output mismatch')
    best=max(range(len(probabilities)),key=lambda i:probabilities[i])
    runner=max(p for i,p in enumerate(probabilities) if i!=best)
    return pool[best] if best<len(pool) and probabilities[best]>=.55 and probabilities[best]-runner>=.15 else base
