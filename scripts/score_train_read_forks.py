"""Validate sealed inference trees, then score equally budgeted reading actions by exact gold step."""
from collections import Counter,defaultdict
import json
from itertools import combinations
from pathlib import Path

import dev_read_value_ab as dev
from train_read_forks import ROOT,DEST,PLAN,N
from fa_exp.io import read_json,read_jsonl,sha256_file,write_json,write_jsonl
from p2_common import body_hash
from prepare_p3_pilot import selected_labels


def count_scope(rows):
    return dict(traces=len(rows),groups=len({r['group_id'] for r in rows}),
                frameworks=dict(Counter(r['subset'] for r in rows)))


def main():
    seal=read_json(DEST/'sealed.json'); freeze=read_json(DEST/'freeze.json')
    assert N==seal['traces'] and seal['plan_sha256']==freeze['plan_sha256']==sha256_file(PLAN)
    assert all(sha256_file(DEST/n)==v for n,v in seal['files'].items())
    cases={r['trace_id']:r for r in read_jsonl(PLAN)}
    trees=[t for f in sorted(DEST.glob('*_trees.jsonl')) for t in read_jsonl(f)]
    assert len(cases)==len(trees)==N and {t['trace_id'] for t in trees}==set(cases)
    calls={};call_count=0
    for f in sorted(DEST.glob('*_calls.jsonl')):
        for r in read_jsonl(f):
            call_count+=1
            if r['key'] in calls and calls[r['key']]!=r['answer']:
                raise ValueError('Different answers for identical request')
            calls[r['key']]=r['answer']
    labels=selected_labels(set(cases))
    traces=[]; states=[]; informative=[]; framework=defaultdict(list)
    for t in sorted(trees,key=lambda z:z['trace_id']):
        tid=t['trace_id'];c=cases[tid]; g=set(labels[tid]['gold_step_ids'])
        nodes={tuple(n['opened']):n for n in t['nodes']}
        assert len(nodes)==len(t['nodes'])
        root=nodes[()]; roots=root['menu']; seeds=t['seeds']; used=set()
        def tip(path):
            n=nodes[path]; key=n['judgment']; answer=calls[key]
            return dict(reads=list(path),pred=n['choice'],hit=n['choice'] in g,
                        p_gold=round(sum(p for s,p in answer['probabilities'].items() if s in g),5),request_key=key)
        def subtree(path):
            used.add(path); n=nodes[path];req=dev.verdict_request(c,path)
            assert n['judgment']==body_hash(req) and calls[n['judgment']]['choice']==n['choice']
            assert len(path)==len(set(path)) and all(c['offsets'][s]['source_tokens']==64 for s in path)
            expected=list(dev.menu(c,seeds,path)) if len(path)<2 else []
            assert n['menu']==expected
            if expected:
                probs=calls[n['judgment']]['probabilities']
                assert n['suspicion_choice']==max(expected,key=lambda s:(probs[s],dev.tie(tid,s)))
            return [v for s in expected for v in subtree((*path,s))] if expected else [tip(path)]
        ends=subtree(())
        assert used==set(nodes)
        def rows_from(prefix,style):
            records=[]
            for next_read in nodes[prefix]['menu']:
                p=(*prefix,next_read)
                if style=='first_then_A' and nodes[p]['menu']:p=(*p,nodes[p]['suspicion_choice'])
                records.append(dict(action=next_read,**tip(p)))
            return records
        root_one=rows_from((),'first_read')
        root_follow=rows_from((),'first_then_A')
        if len(roots)>=2:
            assert all(len(o['reads'])==2 for o in root_follow)
        mixed_types=set()
        def record(prefix,kind,outcomes):
            if len(outcomes)<2:return
            good=[o['action'] for o in outcomes if o['hit']];bad=[o['action'] for o in outcomes if not o['hit']]
            r=dict(trace_id=tid,group_id=c['group_id'],subset=c['subset'],prefix=list(prefix),kind=kind,
                   base=tip(prefix),gold_steps=sorted(g),actions=outcomes,mixed=bool(good and bad),
                   correct_actions=good,wrong_actions=bad,n_contrasts=len(good)*len(bad))
            states.append(r)
            if r['mixed']:
                mixed_types.add(kind)
                informative.append({**r,'revealed_text':{s:c['cards'][s] for s in {s for o in outcomes for s in o['reads']}}})
        record((),'first_read',root_one)
        record((),'first_then_A',root_follow)
        for sid in roots:record((sid,),'second_after_same_first',rows_from((sid,),'second_after_same_first'))
        double=[z for z in ends if len(z['reads'])==2]
        relevant=lambda rows: any(o['hit'] for o in rows) and any(not o['hit'] for o in rows)
        terminal_mix=relevant(ends)
        default_path=()
        while nodes[default_path]['menu']:
            default_path=(*default_path,nodes[default_path]['suspicion_choice'])
        suspicion_terminal=tip(default_path)
        gold_steps=sorted(g)
        r=dict(trace_id=tid,group_id=c['group_id'],subset=c['subset'],gold_steps=gold_steps,initial_top3=seeds,
               baseline=tip(()),first_options=len(roots),nodes=len(nodes),legal_paths=len(ends),
               n_distinct_terminal_sets=len({tuple(sorted(o['reads'])) for o in ends}),
               n_distinct_two_sets=len({tuple(sorted(o['reads'])) for o in double}),
               mixed_one='first_read' in mixed_types,mixed_first_then_A='first_then_A' in mixed_types,
               mixed_second='second_after_same_first' in mixed_types,mixed_terminal=terminal_mix,
               mixed_exactly_two=relevant(double),any_read_supervision=bool(mixed_types),
               fixed_horizon_supervision=bool(mixed_types&{'first_then_A','second_after_same_first'}),
               any_root_correct=any(o['hit'] for o in root_one),any_leaf_correct=any(o['hit'] for o in ends),
               suspicion_terminal=suspicion_terminal,
               hit_with_stop=any(n['choice'] in g for n in nodes.values()),first_read=root_one,
               first_then_A=root_follow,terminal=ends)
        traces.append(r);framework[c['subset']].append(r)

    write_jsonl(DEST/'per_trace_scored.jsonl',traces)
    write_jsonl(DEST/'fork_states_scored.jsonl',states)
    write_jsonl(DEST/'informative_states.jsonl',informative)
    flags=['mixed_one','mixed_first_then_A','mixed_second','mixed_terminal','mixed_exactly_two',
           'any_read_supervision','fixed_horizon_supervision']
    def stats(rs):
        return dict(**count_scope(rs),first_menu_hist=dict(Counter(r['first_options'] for r in rs)),
                    multiple_first=count_scope([r for r in rs if r['first_options']>=2]),
                    multiple_terminal_sets=count_scope([r for r in rs if r['n_distinct_terminal_sets']>=2]),
                    multiple_two_sets=count_scope([r for r in rs if r['n_distinct_two_sets']>=2]),
                    categories={k:count_scope([r for r in rs if r[k]]) for k in flags},
                    baseline_correct=sum(r['baseline']['hit'] for r in rs),
                    possible_hit_stop_or_read=sum(r['hit_with_stop'] for r in rs),
                    possible_hit_complete_path=sum(r['any_leaf_correct'] for r in rs),
                    suspicion_terminal_correct=sum(r['suspicion_terminal']['hit'] for r in rs),
                    oracle_improvable_over_suspicion=count_scope([r for r in rs if r['any_leaf_correct'] and not r['suspicion_terminal']['hit']]),
                    suspicion_correct_but_another_path_wrong=count_scope([r for r in rs if r['suspicion_terminal']['hit'] and r['mixed_terminal']]))
    out=stats(traces)
    out.update(inference_hosts=dict(Counter(t['host'] for t in trees)),native_requests=call_count,
               unique_requests=len(calls),tree_nodes=sum(r['nodes'] for r in traces),
               terminal_paths=sum(r['legal_paths'] for r in traces),by_framework={s:stats(rs) for s,rs in framework.items()},
               labels='Formal benchmark Step metric: membership in any gold_step_ids; exact step, actor not required.',
               protocol_matched_examples=freeze['matched_dev_projections'])
    out['state_metrics']={}
    for k in ('first_read','first_then_A','second_after_same_first'):
        allrows=[r for r in states if r['kind']==k]; mixed=[r for r in allrows if r['mixed']]
        out['state_metrics'][k]=dict(eligible_states=len(allrows),mixed_states=len(mixed),
            mixed_traces=len({r['trace_id'] for r in mixed}),mixed_groups=len({r['group_id'] for r in mixed}),
            correct_wrong_action_pairs=sum(r['n_contrasts'] for r in mixed))
    write_json(DEST/'summary.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='by_framework'},indent=2))


if __name__=='__main__':main()

