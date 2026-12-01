"""Score saved development forks only after the blind inference stage is sealed."""
from collections import Counter,defaultdict
import json
import random
from statistics import mean
from dev_read_value_ab import DEST,PLAN,ROOT,MENU,READ,HOPS,verdict_request,value_request,menu
from fa_exp.io import read_json,read_jsonl,sha256_file,write_json,write_jsonl
from fa_exp.eval.score import score_pair
from p2_common import body_hash


def paired(rows, left, right):
    wins=sum(bool(x[left] and not x[right]) for x in rows)
    losses=sum(bool(x[right] and not x[left]) for x in rows)
    return dict(only_left=wins,only_right=losses,net=wins-losses,ties=len(rows)-wins-losses)


def group_ci(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['group_id']].append(int(r['B'])-int(r['A']))
    vals=[(sum(v),len(v)) for v in groups.values()]
    rng=random.Random(42);draws=[]
    for _ in range(2000):
        samp=rng.choices(vals,k=len(vals));draws.append(100*sum(x for x,_ in samp)/sum(y for _,y in samp))
    return [round(sorted(draws)[i],2) for i in (50,1949)]


def metrics(rows):
    return dict(n=len(rows),step_correct={k:sum(r[k] for r in rows) for k in ('base','A','B')},
                joint_correct={k:sum(r['joint'][k] for r in rows) for k in ('base','A','B')},
                A_vs_base=paired(rows,'A','base'),B_vs_base=paired(rows,'B','base'),B_vs_A=paired(rows,'B','A'),
                initial_top3_missed=sum(r['outside'] for r in rows),
                opened_gold_outside={k:sum(r['outside'] and r['opened_gold'][k] for r in rows) for k in ('A','B')},
                final_gold_outside={k:sum(r['outside'] and r[k] for r in rows) for k in ('A','B')})


def main():
    maps={c['trace_id']:c for c in read_jsonl(PLAN)}
    branches=list(read_jsonl(DEST/'branches.jsonl'))
    fr=read_json(DEST/'freeze.json')
    assert len(branches)==140==len(maps) and {b['trace_id'] for b in branches}==set(maps)
    assert sha256_file(PLAN)==fr['plan_sha256']
    calls={r['key']:r for r in read_jsonl(DEST/'model_calls.jsonl')}
    assert all(r['response']['usage']['input_tokens']==r['input_tokens'] for r in calls.values())
    write_json(DEST/'sealed.json',dict(branch_sha256=sha256_file(DEST/'branches.jsonl'),calls_sha256=sha256_file(DEST/'model_calls.jsonl'),
                                      cases=len(branches),native_requests=len(calls),plan_sha256=fr['plan_sha256']))
    labels={r['trace_id']:r for r in read_jsonl(ROOT/'data/private_labels/p3_formal_v1/dev_labels.jsonl')}
    assert set(labels)==set(maps)
    scored=[];fork_scores=[]; costs={}; node_counts=Counter(); round2=Counter()
    for b in branches:
        tid=b['trace_id']; c=maps[tid]; nodes={tuple(n['opened']):n for n in b['nodes']}
        label=labels[tid];gold=set(label['gold_step_ids']);root=nodes[()]
        def correct(step):return step in gold
        guesses={'base':b['base'],'A':b['A']['pred_step'],'B':b['B']['pred_step']}
        joint={k:score_pair(dict(valid_output=True,pred_step_id=s,pred_agent_id=c['actors'][s]),label)['joint_correct'] for k,s in guesses.items()}
        assert len(b['seeds'])==3 and b['base']==b['seeds'][0]
        for chosen,n in nodes.items():
            assert n['judgment']==body_hash(verdict_request(c,chosen))
            resp=calls[n['judgment']]['response']['answers']['decisive_step']
            assert n['choice']==resp['choice'] and set(resp['probabilities'])==set(c['question']['criteria'])
            expected=menu(c,b['seeds'],chosen) if len(chosen)<HOPS else {}
            assert set(expected)==set(n['menu'])
            assert len(chosen)==len(set(chosen)) and len(chosen)<=HOPS and len(expected)<=MENU
            assert all(c['offsets'][s]['source_tokens']==READ and c['cards'][s] not in c['base'] for s in chosen)
            assert all((*chosen,s) in nodes for s in n['menu'])
            if n.get('value_requests'):
                assert set(n['value_requests'])==set(expected)
                for sid,key in n['value_requests'].items():
                    assert key==body_hash(value_request(c,chosen,b['seeds'],n['choice'],sid,expected[sid]))
                    p=calls[key]['response']['answers']['read_use']['probabilities']
                    assert abs(n['values'][sid]-p['direct']-.5*p['lead'])<1e-8
        for arm in ('A','B'):
            path=b[arm]['opened'];assert nodes[tuple(path)]['choice']==guesses[arm]
            for depth,s in enumerate(path):assert s==nodes[tuple(path[:depth])][arm]
        if b['B']['opened']:
            state2=(b['B']['opened'][0],)
            n2=nodes[state2]
            if len(n2['menu'])>=2:
                a2=n2['A']; b2=n2['B']
                round2['states']+=1
                round2['different_actions']+=a2!=b2
                ca=correct(nodes[(*state2,a2)]['choice']); cb=correct(nodes[(*state2,b2)]['choice'])
                round2['B_only_correct']+=cb and not ca
                round2['A_only_correct']+=ca and not cb
        forkmap={x['first']:x for x in b['forks']}
        fixed={k:(correct(forkmap[b[k]['opened'][0]]['final']) if b[k]['opened'] else correct(b['base'])) for k in ('A','B')}
        outcomes=[correct(x['final']) for x in b['forks']]
        leaves=[correct(n['choice']) for n in nodes.values() if not n['menu']]
        row=dict(trace_id=tid,group_id=b['group_id'],subset=b['subset'],gold_steps=sorted(gold),initial_top3=b['seeds'],
                 outside=not bool(set(b['seeds'])&gold),predictions=guesses,**{k:correct(v) for k,v in guesses.items()},
                 joint=joint,opened={k:b[k]['opened'] for k in ('A','B')},
                 opened_gold={k:bool(set(b[k]['opened'])&gold) for k in ('A','B')},
                 first_menu_size=len(root['menu']),A_fixed=fixed['A'],B_fixed=fixed['B'],
                 genuine_first_choice=len(root['menu'])>=2,first_choice_diff=bool(root['menu'] and root['A']!=root['B']),
                 path_diff=b['A']['opened']!=b['B']['opened'],fixed_first_oracle=(any(outcomes) if outcomes else correct(b['base'])),
                 different_actual_final_set=set(b['A']['opened'])!=set(b['B']['opened']),
                 different_available_final_sets=len({tuple(sorted(n['opened'])) for n in nodes.values() if not n['menu']})>1,
                 different_available_final_predictions=len({n['choice'] for n in nodes.values() if not n['menu']})>1,
                 different_one_read_correctness=len({correct(x['one_read']) for x in b['forks']})>1,
                 mixed_first=any(outcomes) and not all(outcomes),mixed_leaf=any(leaves) and not all(leaves),
                 leaf_oracle=any(leaves),stop_or_read_oracle=any(correct(n['choice']) for n in nodes.values()))
        scored.append(row)
        fork_scores.append(dict(trace_id=tid,group_id=b['group_id'],gold_steps=sorted(gold),states=[
            dict(reads=list(chosen),prediction=n['choice'],correct=correct(n['choice']),next_options=list(n['menu']),
                 margins={s:int(correct(nodes[(*chosen,s)]['choice']))-int(correct(n['choice'])) for s in n['menu']})
            for chosen,n in nodes.items()],common_continuations=[
            dict(**x,one_read_correct=correct(x['one_read']),continued_correct=correct(x['final'])) for x in b['forks']]))
        node_counts.update({'verdict_tree_nodes':len(nodes),'complete_paths':len(leaves)})
    for arm in ('A','B'):
        used=[calls[k] for b in branches for k in b[arm]['request_keys']]
        costs[arm]=dict(logical_requests=len(used),input_tokens=sum(r['input_tokens'] for r in used),
            model_ms=sum(r['response']['measurement']['model_wall_ms'] for r in used),
            summed_request_ms=sum(r['roundtrip_ms'] for r in used),
            reads=sum(len(b[arm]['opened']) for b in branches),
            read_count_histogram=dict(Counter(len(b[arm]['opened']) for b in branches)),
            repeated_source_text_reads=sum(len(b[arm]['opened'])>1 and
                maps[b['trace_id']]['cards'][b[arm]['opened'][1]] in maps[b['trace_id']]['cards'][b[arm]['opened'][0]]
                for b in branches))
    m=metrics(scored);m['paired_step_delta_pp_ci95']=group_ci(scored)
    m['by_framework']={s:metrics([r for r in scored if r['subset']==s]) for s in sorted({r['subset'] for r in scored})}
    m['costs']=costs;m['native_requests_executed']=len(calls);m['fork_tree']=dict(node_counts)
    m['first_menu_size_histogram']=dict(sorted(Counter(r['first_menu_size'] for r in scored).items()))
    m['fixed_continuation_B_vs_A']=paired(scored,'B_fixed','A_fixed')
    m['first_choice_differences']=sum(r['first_choice_diff'] for r in scored)
    m['path_differences']=sum(r['path_diff'] for r in scored)
    m['changed_final_evidence_set']=sum(r['different_actual_final_set'] for r in scored)
    m['multiple_attainable_final_sets']=sum(r['different_available_final_sets'] for r in scored)
    m['multiple_attainable_final_step_predictions']=sum(r['different_available_final_predictions'] for r in scored)
    m['multiple_possible_one_read_correctness']=sum(r['different_one_read_correctness'] for r in scored)
    distinct=[r for r in scored if r['genuine_first_choice']]
    m['real_first_choice_subgroup']=metrics(distinct)
    m['fixed_first_oracle_correct']=sum(r['fixed_first_oracle'] for r in scored)
    m['fixed_A_correct']=sum(r['A_fixed'] for r in scored);m['fixed_B_correct']=sum(r['B_fixed'] for r in scored)
    m['fixed_continuation_differentiating_traces']=sum(r['mixed_first'] for r in scored)
    m['any_equal_budget_path_differentiating_traces']=sum(r['mixed_leaf'] for r in scored)
    m['best_equal_budget_path_correct']=sum(r['leaf_oracle'] for r in scored)
    m['best_stop_or_read_correct']=sum(r['stop_or_read_oracle'] for r in scored)
    m['oracle_additional_base_errors_with_any_read_path']=sum(not r['base'] and r['stop_or_read_oracle'] for r in scored)
    m['second_choice_on_B_visited_states']=dict(round2)
    m['task_groups']=len({r['group_id'] for r in scored})
    write_jsonl(DEST/'per_trace_scored.jsonl',scored)
    write_jsonl(DEST/'forks_scored.jsonl',fork_scores)
    write_json(DEST/'summary.json',m)
    print(json.dumps({k:v for k,v in m.items() if k!='by_framework'},ensure_ascii=True,indent=2))


if __name__=='__main__': main()

