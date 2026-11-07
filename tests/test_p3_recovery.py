"""Recovery must commit atomically and preserve complete numerical state."""
import ast
from collections import Counter
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import p3r_io as recovery


def test_only_pinned_control_boundaries_are_instrumented(tmp_path,monkeypatch):
    source=(ROOT/'vendor/kev/kev/train.py').read_text()
    tree=ast.parse(source);parts={n.name:ast.get_source_segment(source,n)+'\n' for n in tree.body if isinstance(n,ast.FunctionDef)}
    fake=SimpleNamespace(parse_args=lambda:None,main=lambda:None)
    monkeypatch.setattr(recovery.inspect,'getfile',lambda _:str(ROOT/'vendor/kev/kev/train.py'))
    monkeypatch.setattr(recovery.inspect,'getsource',lambda fn:parts['main' if fn is fake.main else 'parse_args'])
    path=tmp_path/'patch.diff';recovery.install(fake,object(),path)
    diff=path.read_text()
    assert '_p3r_io.boundary(locals())' in diff and '_p3r_io.restore(locals())' in diff
    for operation in ['opt.step()', 'sched.step()', '(loss / group_records).backward()', 'clip_grad_norm_']:
        assert not any(operation in line for line in diff.splitlines() if line.startswith(('+','-')))


def torch_modules():
    return pytest.importorskip('torch'),pytest.importorskip('numpy')


def build_frame(tmp_path,torch):
    data=tmp_path/'approved.jsonl';data.write_text('{}\n')
    args=SimpleNamespace(data=str(data),full_ft=False,epochs=1,batch=1,accum=8,length_sort=False,pass_tokens_max=0,lr=1e-5)
    model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Dropout(.05),torch.nn.Linear(5,2))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-5,total_steps=3,pct_start=.1)
    reqs=[{'_meta':{'id':str(i)}} for i in range(17)];rng=random.Random(43);rng.shuffle(reqs)
    return dict(a=args,model=model,opt=opt,sched=sched,world=1,steps=3,dev='cpu',ep=0,rng=rng,reqs=reqs,
                plan=[([r],8 if i<16 else 1,(i+1)%8==0 or i==16) for i,r in enumerate(reqs)],
                ends_step=True,step=1,seen=8,tokens_seen=8,peak_mem=0,optimizer_seconds=0.,step_seconds=[.1],
                grad_norms=[[.1]],run=Counter(),t0=time.time(),mb=7)


def test_complete_restore_and_uncommitted_loss_rollback(tmp_path):
    torch,np=torch_modules();torch.manual_seed(43);np.random.seed(43);random.seed(43)
    frame=build_frame(tmp_path,torch);progress=tmp_path/'loss.jsonl'
    io=recovery.ResumeIO(tmp_path/'run',progress,{'protocol':'frozen'})
    for i in range(8):
        (frame['model'](torch.arange(3,dtype=torch.float32))[0]/8).backward()
    frame['opt'].step();frame['sched'].step();frame['opt'].zero_grad()
    progress.write_text('{}\n'*8);io.forward_calls=8;io.boundary(frame)
    expected={k:v.detach().clone() for k,v in frame['model'].named_parameters()}
    expected_rng=(random.random(),float(np.random.rand()),torch.rand(4))
    progress.write_text('{}\n'*8+'{"uncommitted":true}\npartial')
    resumed=build_frame(tmp_path,torch);resumed_io=recovery.ResumeIO(tmp_path/'run',progress,{'protocol':'frozen'})
    position=resumed_io.restore(resumed);assert position['step']==1 and position['microbatch']==8
    resumed_io.epoch_ready(resumed)
    assert random.random()==expected_rng[0] and float(np.random.rand())==expected_rng[1]
    assert torch.equal(torch.rand(4),expected_rng[2])
    assert all(torch.equal(p,expected[n]) for n,p in resumed['model'].named_parameters())
    assert progress.read_text()=='{}\n'*8 and list((io.folder/'attempt_logs').glob('*.jsonl'))
    assert resumed['sched'].state_dict()==frame['sched'].state_dict()
    resumed['a'].lr=2e-5
    with pytest.raises(AssertionError,match='identity'):
        recovery.ResumeIO(tmp_path/'run',progress,{'protocol':'frozen'}).restore(resumed)


def test_atomic_interrupted_save_keeps_previous_commit(tmp_path,monkeypatch):
    torch,_=torch_modules();io=recovery.ResumeIO(tmp_path/'run',tmp_path/'loss',{})
    first={'counters':{'step':1},'progress':{'count':8},'identity':{'run':'approved'},'tensor':torch.ones(2)}
    io.commit(first);before=(io.folder/'latest.json').read_bytes()
    def broken_save(value,stream):stream.write(b'partial');raise OSError('simulated interrupted write')
    monkeypatch.setattr(torch,'save',broken_save)
    with pytest.raises(OSError):io.commit({**first,'counters':{'step':10}})
    assert (io.folder/'latest.json').read_bytes()==before
    assert recovery.latest_header(io.out)['step']==1


def test_corrupt_state_is_rejected(tmp_path):
    torch,_=torch_modules();io=recovery.ResumeIO(tmp_path/'run',tmp_path/'loss',{})
    io.commit({'counters':{'step':1},'progress':{'count':8},'identity':{}})
    (io.folder/'state-step000001.pt').write_bytes(b'corruption')
    with pytest.raises(AssertionError):recovery.latest_header(io.out)


def test_interruption_after_rename_before_pointer_can_recommit(tmp_path,monkeypatch):
    torch,_=torch_modules();io=recovery.ResumeIO(tmp_path/'run',tmp_path/'loss',{})
    first={'counters':{'step':1},'progress':{'count':8},'identity':{},'tensor':torch.ones(2)}
    io.commit(first);original=recovery.atomic_json
    def pointer_failure(path,value):
        if Path(path).name=='latest.json':raise OSError('power loss before pointer publication')
        return original(path,value)
    monkeypatch.setattr(recovery,'atomic_json',pointer_failure)
    next_state={**first,'counters':{'step':10}}
    with pytest.raises(OSError):io.commit(next_state)
    assert recovery.latest_header(io.out)['step']==1
    orphan_bytes=(io.folder/'state-step000010.pt').read_bytes()
    monkeypatch.setattr(recovery,'atomic_json',original)
    io.commit(next_state)
    assert recovery.latest_header(io.out)['step']==10
    archived=list((io.folder/'unpublished_generations').iterdir())
    assert len(archived)==1 and archived[0].read_bytes()==orphan_bytes
    with pytest.raises(AssertionError,match='published'):
        io.commit(next_state)


def test_diagnostic_determinism_is_scoped_and_keeps_native_cumsum():
    torch,_=torch_modules()
    from p3r_diagnostic import deterministic_diagnostic
    before=(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.deterministic)
    x=torch.arange(8,dtype=torch.float32,requires_grad=True)
    with pytest.raises(RuntimeError,match='test exit'):
        with deterministic_diagnostic() as info:
            x.cumsum(0).sum().backward()
            assert torch.are_deterministic_algorithms_enabled()
            assert info['cumsum_native_exemptions']==2
            raise RuntimeError('test exit')
    assert torch.equal(x.grad,torch.arange(8,0,-1,dtype=torch.float32))
    assert before==(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.deterministic)
