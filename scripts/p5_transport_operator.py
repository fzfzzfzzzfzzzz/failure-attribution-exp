"""Finite directed diffusion and constrained mixture inversion, not causal proof."""
import numpy as np


def transition(nodes, edges, *, typed=True, permutation=None):
    """Column-stochastic transition; sinks hold their mass."""
    index={node:i for i,node in enumerate(nodes)}
    if len(index)!=len(nodes):raise ValueError('duplicate node')
    matrix=np.zeros((len(nodes),len(nodes)),dtype=np.float64)
    mapping=dict(zip(nodes,permutation,strict=True)) if permutation is not None else dict(zip(nodes,nodes))
    if set(mapping.values())!=set(nodes):raise ValueError('invalid permutation')
    for e in edges:
        if typed and not e['accepted']:continue
        if e['source'] not in index or e['target'] not in index:continue
        source=index[mapping[e['source']]];target=index[mapping[e['target']]]
        if source!=target:matrix[target,source]=1.
    for j in range(len(nodes)):
        total=matrix[:,j].sum()
        if total:matrix[:,j]/=total
        else:matrix[j,j]=1.
    return matrix


def diffusion(matrix, alpha, depth):
    if not 0<=alpha<1 or depth not in (1,2,4):raise ValueError('unsupported diffusion setting')
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not np.allclose(matrix.sum(axis=0),1):raise ValueError('not column stochastic')
    power=np.eye(len(matrix));total=power.copy();normalizer=1.
    for i in range(1,depth+1):
        power=matrix@power;total+=alpha**i*power;normalizer+=alpha**i
    return total/normalizer


def observation_matrix(kernel, node_ids, observed_ids, pool, noise=1e-6):
    indices={node:i for i,node in enumerate(node_ids)}
    if not set(pool)<=set(observed_ids) or not set(observed_ids)<=set(node_ids):raise ValueError('source/observation outside frozen view')
    matrix=kernel[np.ix_([indices[n] for n in observed_ids],[indices[n] for n in pool])]
    sums=matrix.sum(axis=0)
    if np.any(sums<=0):raise ValueError('unobservable candidate source')
    matrix/=sums
    return (1-noise)*matrix+noise/len(observed_ids)


def inversion(matrix, observed, prior, beta, *, max_iterations=512,tolerance=1e-8):
    """EM for fractional observations + beta*KL(prior||q); no sparsity guarantee."""
    observed=np.asarray(observed,dtype=float);prior=np.asarray(prior,dtype=float)
    if beta<0 or np.any(observed<0) or np.any(prior<=0) or not np.isclose(observed.sum(),1) or not np.isclose(prior.sum(),1):raise ValueError('invalid mixture inputs')
    if not np.allclose(matrix.sum(axis=0),1) or np.any(matrix<=0):raise ValueError('invalid observation kernel')
    if matrix.shape!=(len(observed),len(prior)):raise ValueError('matrix dimensions differ')
    q=prior.copy();converged=False
    def loss(x):
        mixture=matrix@x
        positive=observed>0
        return float(np.sum(observed[positive]*np.log(observed[positive]/mixture[positive]))+beta*np.sum(prior*np.log(prior/np.maximum(x,1e-300))))
    initial_loss=loss(q)
    for iteration in range(1,max_iterations+1):
        expected=q*(matrix.T@(observed/np.maximum(matrix@q,1e-300)))
        updated=(expected+beta*prior)/(1+beta);updated/=updated.sum()
        difference=float(np.max(np.abs(updated-q)));q=updated
        if difference<=tolerance:converged=True;break
    final_loss=loss(q)
    if final_loss>initial_loss+1e-9:raise ArithmeticError('mixture objective increased')
    return q,dict(converged=converged,iterations=iteration,initial_loss=initial_loss,final_loss=final_loss,max_last_change=difference)


def accumulated(matrix,observed,prior,beta):
    scores=matrix.T@observed
    scores/=scores.sum()
    scores=(scores+beta*prior)/(1+beta)
    return scores


def choose(pool,scores,base,*,valid=True):
    """Original review thresholds; no expansion of the outer routing gate."""
    if not valid:return base
    order=sorted(range(len(pool)),key=lambda i:(-scores[i],pool[i]!=base,i))
    first=order[0]
    if len(order)<2:return base
    if scores[first]>=.55 and scores[first]-scores[order[1]]>=.15:return pool[first]
    return base
