"""Standard trace-weighted candidate logistic regression and graph-feature controls."""
import hashlib
import math
import numpy as np


def group_fold(group, config):
    return int(hashlib.sha256((config['fold_key']+group).encode()).hexdigest(),16)%config['grouped_inner_folds']


def feature_vectors(row, answer, config, permutation_seed=None):
    pool=row['pool'];base=row['base_answer']['choice'];q=answer['probabilities'];top=answer['choice']
    if set(q)!=set(pool) or base not in pool:
        raise ValueError('model candidate sets differ')
    p={n:row['base_answer']['probabilities'].get(n,0.0) for n in pool}
    mass=sum(p.values())
    if mass<=0:
        raise ValueError('no base probability in pool')
    p={n:v/mass for n,v in p.items()}
    nodes=row['nodes'];mapping={n:n for n in nodes}
    if permutation_seed is not None:
        seed=int(hashlib.sha256((str(permutation_seed)+':'+row['trace_id']).encode()).hexdigest()[:16],16)
        mapping=dict(zip(nodes,np.random.default_rng(seed).permutation(nodes).tolist(),strict=True))
    graph={n:set() for n in nodes};incoming={n:set() for n in nodes}
    for edge in row['edges']:
        if edge['accepted'] and edge['source'] in mapping and edge['target'] in mapping:
            a,b=mapping[edge['source']],mapping[edge['target']]
            if a in graph and b in graph:
                graph[a].add(b);incoming[b].add(a)
    def ancestor(a,b):
        if a==b or a not in graph or b not in graph:
            return 0.0
        seen={a};stack=[a]
        while stack:
            v=stack.pop()
            for child in graph[v]:
                if child==b:return 1.0
                if child not in seen:
                    seen.add(child);stack.append(child)
        return 0.0
    actors={h['step_id']:h['agent_id'] for h in row['headers']}
    last=max(int(h['step_id'][1:]) for h in row['headers'])
    ps=sorted(q.values(),reverse=True);margin=ps[0]-(ps[1] if len(ps)>1 else 0)
    result={m:{} for m in config['feature_arms']};floor=config['probability_floor']
    for c in pool:
        common=[p[c],q[c],math.log(max(p[c],floor)),math.log(max(q[c],floor)),q[c]-p[c],
            float(c==base),float(c==top),int(c[1:])/max(last,1),float(actors[c]==actors[base]),
            row['base_answer'].get('confidence',max(row['base_answer']['probabilities'].values())),ps[0],margin]
        structural=[len(incoming.get(c,set()))/max(len(nodes)-1,1),len(graph.get(c,set()))/max(len(nodes)-1,1),
            ancestor(c,base),ancestor(base,c),ancestor(c,top),ancestor(top,c)]
        if len(common)!=len(config['features_without_graph']) or len(structural)!=len(config['additional_graph_features']):
            raise ValueError('feature schema differs')
        result['probability_position'][c]=common
        result['with_graph'][c]=common+structural
    return result


def sigmoid(x):
    return np.exp(-np.logaddexp(0,-x))


def fit(x,y,weights,l2,config):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);w=np.asarray(weights,dtype=float)
    if x.ndim!=2 or len(y)!=len(x) or len(w)!=len(x) or not np.isfinite(x).all() or not set(y)<= {0.0,1.0} or np.any(w<=0):
        raise ValueError('invalid candidate fit data')
    w=w/w.sum();mean=np.sum(x*w[:,None],axis=0);variance=np.sum((x-mean)**2*w[:,None],axis=0)
    scale=np.sqrt(variance);scale[scale<1e-10]=1.0
    z=np.column_stack((np.ones(len(x)),(x-mean)/scale));beta=np.zeros(z.shape[1])
    rate=float(np.clip(np.dot(w,y),1e-6,1-1e-6));beta[0]=math.log(rate/(1-rate))
    penalty=np.full(len(beta),l2);penalty[0]=0
    def loss(b):
        linear=z@b
        return float(np.dot(w,np.logaddexp(0,linear)-y*linear)+.5*np.dot(penalty*b,b))
    converged=False
    for iteration in range(config['maximum_iterations']):
        prob=sigmoid(z@beta);gradient=z.T@(w*(prob-y))+penalty*beta
        if np.max(np.abs(gradient))<=config['gradient_tolerance']:
            converged=True;break
        hessian=z.T@((w*prob*(1-prob))[:,None]*z)+np.diag(penalty+1e-10)
        direction=np.linalg.solve(hessian,gradient);old=loss(beta);step=1.0
        while step>1e-12 and loss(beta-step*direction)>old-1e-4*step*float(gradient@direction):
            step*=.5
        if step<=1e-12:
            raise RuntimeError('risk solver line search failed')
        beta-=step*direction
    if not converged:
        raise RuntimeError('risk solver did not converge')
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=beta.tolist(),l2=l2,
                iterations=iteration,converged=True,objective=loss(beta),weighted_positive_rate=rate)


def predict(model,x):
    x=np.asarray(x,dtype=float)
    z=np.column_stack((np.ones(len(x)),(x-np.array(model['mean']))/np.array(model['scale'])))
    return sigmoid(z@np.array(model['coefficients'])).tolist()


def choose(pool,scores,base,config):
    if not scores:
        return base
    if set(scores)!=set(pool) or base not in pool:
        raise ValueError('risk candidate membership differs')
    order=sorted(pool,key=lambda c:(-scores[c],pool.index(c)))
    best=order[0];runner=scores[order[1]] if len(order)>1 else 0.0
    return best if scores[best]>=config['replacement_probability'] and scores[best]-runner>=config['replacement_margin'] else base
