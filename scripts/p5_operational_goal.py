"""Collapse action-equivalent goal classes while retaining an explicit abstention flag."""
def event(answer):
    p=answer['probabilities'];values=dict(valid=p['direct']+p['subtask'],changed=p['changed'],unclear=p['unclear'])
    return dict(choice=max(values,key=values.get),probabilities=values)


def guarded(native,qwen):
    result=event(qwen);veto=native['choice']=='unclear'
    # Scores remain raw event sums. Do not pretend the veto is a calibrated probability.
    return dict(choice='unclear' if veto else result['choice'],probabilities=result['probabilities'],native_unclear_veto=veto)


def metrics(rows,decisions,labels,gate):
    per={k:sum(labels[r]==k and decisions[r]['choice']==k for r in rows) for k in ('valid','changed','unclear')}
    false_changed=sum(labels[r]!='changed' and decisions[r]['choice']=='changed' for r in rows)
    return dict(n=len(rows),correct=sum(per.values()),per_class=per,false_changed_from_nonchanged=false_changed,
        passed=sum(per.values())>=gate['correct'] and all(per[k]>=v for k,v in gate['per_class'].items()) and false_changed<=1)
