"""Complete, atomic LoRA resume state; native forward/loss/optimizer stay intact."""
import copy
import datetime
import difflib
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import time

NATIVE_SHA = '73b76371a002d04c98b3ff80f493615f9518990ba2d39cfdb55c3095d6a17731'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.partial-{os.getpid()}')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    if os.name != 'nt':
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)


def latest_header(out, required=True):
    folder = Path(out) / 'resume'
    pointer = folder / 'latest.json'
    if not pointer.exists():
        if required: raise AssertionError('partial run has no complete resume point; archive before restart')
        return None
    item = json.loads(pointer.read_text())
    assert item['schema'] == 'p3-lora-resume-v1'
    path = folder / item['file']
    assert path.parent == folder and path.name.startswith('state-step') and path.suffix == '.pt'
    assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], 'resume state checksum mismatch'
    return item


def cpu_copy(value):
    import torch
    if torch.is_tensor(value): return value.detach().to('cpu', copy=True)
    if isinstance(value, dict): return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_copy(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def rng_state():
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def set_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def named_trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


class PlannedInterruption(Exception):
    pass


class ResumeIO:
    def __init__(self, out, progress, identity, *, every=10, stop_after=0):
        self.out, self.progress, self.identity = Path(out), Path(progress), identity
        self.folder = self.out / 'resume'
        self.every, self.stop_after = every, stop_after
        self.pending = None
        self.forward_calls = 0
        self.prior_wall = 0.
        self.started = time.perf_counter()
        self.step = 0

    def can_resume(self, out):
        assert Path(out).resolve() == self.out.resolve()
        return latest_header(out, required=False) is not None

    def identity_for(self, frame):
        import torch
        a, model, opt = frame['a'], frame['model'], frame['opt']
        names = {id(p): n for n, p in named_trainable(model).items()}
        return dict(**self.identity, args=vars(a), data_sha256=sha(a.data),
                    parameter_groups=[[names[id(p)] for p in group['params']] for group in opt.param_groups],
                    optimizer_steps=frame['steps'], torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    deterministic=torch.are_deterministic_algorithms_enabled(), cudnn_benchmark=torch.backends.cudnn.benchmark)

    def restore(self, frame):
        import torch
        a = frame['a']
        assert not a.full_ft and frame['world'] == 1 and a.epochs == 1
        assert a.batch == 1 and a.accum == 8 and not a.length_sort and not a.pass_tokens_max
        header = latest_header(self.out, required=False)
        if header is None: return None
        state = torch.load(self.folder / header['file'], map_location='cpu', weights_only=False)
        assert state['identity'] == self.identity_for(frame), 'resume identity/arguments changed'
        parameters = named_trainable(frame['model'])
        assert list(parameters) == list(state['parameters']), 'trainable parameter order changed'
        with torch.no_grad():
            for name, p in parameters.items():
                saved = state['parameters'][name]
                assert p.shape == saved.shape and p.dtype == saved.dtype
                p.copy_(saved)
            buffers = dict(frame['model'].named_buffers())
            assert list(buffers) == list(state['buffers'])
            for name, value in buffers.items():
                assert value.shape == state['buffers'][name].shape
                value.copy_(state['buffers'][name])
        frame['opt'].load_state_dict(state['optimizer']); frame['sched'].load_state_dict(state['scheduler'])
        self.pending = state
        self.forward_calls = state['progress']['count']; self.prior_wall = state['active_wall_seconds']
        self.step = state['counters']['step']
        self.restore_progress(state['progress'])
        return {**state['counters'], 'run': state['run'], 'dir': header['file']}

    def restore_progress(self, saved):
        with self.progress.open('rb') as stream:
            os.fsync(stream.fileno())
            data = stream.read()
        prefix = data[:saved['bytes']]
        assert len(prefix) == saved['bytes'] and hashlib.sha256(prefix).hexdigest() == saved['sha256']
        assert prefix.endswith(b'\n') and len(prefix.splitlines()) == saved['count']
        if len(data) > len(prefix):
            attempts = self.folder / 'attempt_logs'; attempts.mkdir(exist_ok=True)
            backup = attempts / f'loss-before-resume-{time.time_ns()}-{os.getpid()}.jsonl'
            with backup.open('xb') as stream: stream.write(data)
            temp = self.progress.with_name(self.progress.name + '.rollback')
            with temp.open('wb') as stream:
                stream.write(prefix); stream.flush(); os.fsync(stream.fileno())
            os.replace(temp, self.progress)

    def epoch_ready(self, frame):
        if self.pending is None: return
        state = self.pending
        assert frame['ep'] == state['counters']['epoch']
        order = [r['_meta']['id'] for r in frame['reqs']]
        assert order == state['request_order'], 'replayed shuffle order differs'
        plan = [[r['_meta']['id'] for r in chunk] for chunk, _, _ in frame['plan']]
        assert digest(plan) == state['plan_hash'], 'microbatch plan changed'
        frame['rng'].setstate(state['shuffle_rng'])
        set_rng(state['rng'])
        self.pending = None

    def boundary(self, frame):
        import torch
        assert frame['ends_step']
        self.step = frame['step']
        assert all(p.grad is None for p in named_trainable(frame['model']).values()), 'snapshot must follow zero_grad'
        due = self.step == 1 or self.step % self.every == 0 or self.step == frame['steps'] or self.step == self.stop_after
        if not due: return
        state = self.capture(frame)
        self.commit(state)
        if self.step == self.stop_after: raise PlannedInterruption(f'validated stop at optimizer step {self.step}')

    def capture(self, frame):
        import torch
        torch.cuda.synchronize() if frame['dev'] == 'cuda' else None
        with self.progress.open('rb') as stream:
            os.fsync(stream.fileno())
            data = stream.read()
        assert len(data.splitlines()) == self.forward_calls
        counters = {k: frame[k] for k in ['step', 'seen', 'tokens_seen', 'peak_mem', 'optimizer_seconds', 'step_seconds', 'grad_norms']}
        counters.update(elapsed=time.time() - frame['t0'], epoch=frame['ep'], microbatch=frame['mb'] + 1)
        return dict(identity=self.identity_for(frame), parameters=cpu_copy(named_trainable(frame['model'])),
                    buffers=cpu_copy(dict(frame['model'].named_buffers())),
                    optimizer=cpu_copy(frame['opt'].state_dict()), scheduler=cpu_copy(frame['sched'].state_dict()),
                    rng=rng_state(), shuffle_rng=frame['rng'].getstate(), counters=counters, run=dict(frame['run']),
                    request_order=[r['_meta']['id'] for r in frame['reqs']],
                    plan_hash=digest([[r['_meta']['id'] for r in chunk] for chunk, _, _ in frame['plan']]),
                    progress=dict(bytes=len(data), count=self.forward_calls, sha256=hashlib.sha256(data).hexdigest()),
                    active_wall_seconds=self.prior_wall + time.perf_counter() - self.started)

    def commit(self, state):
        import torch
        self.folder.mkdir(parents=True, exist_ok=True)
        name = f"state-step{state['counters']['step']:06d}.pt"
        final = self.folder / name
        if final.exists():
            published = latest_header(self.out, required=False)
            assert not published or published['file'] != name, 'published resume generations are immutable'
            # A process may die after the state rename and before latest.json.
            # Preserve that unpublished generation before recomputing the step.
            orphaned = self.folder / 'unpublished_generations'
            orphaned.mkdir(exist_ok=True)
            archived = orphaned / f'{name}.{time.time_ns()}-{os.getpid()}'
            os.replace(final, archived)
        temp = self.folder / (name + f'.partial-{os.getpid()}')
        with temp.open('xb') as stream:
            torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, final)
        pointer = self.folder / 'latest.json'
        old = json.loads(pointer.read_text()) if pointer.exists() else None
        if old: atomic_json(self.folder / 'previous.json', old)
        item = dict(schema='p3-lora-resume-v1', file=name, bytes=final.stat().st_size, sha256=sha(final),
                    step=state['counters']['step'], microbatches=state['progress']['count'],
                    identity_hash=digest(state['identity']), committed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic_json(pointer, item)
        keep = {name, old['file'] if old else name}
        for p in self.folder.glob('state-step*.pt'):
            assert p.parent.resolve() == self.folder.resolve()
            if p.name not in keep: p.unlink()
        with (self.progress.parent / 'checkpoint_events.jsonl').open('a') as stream:
            stream.write(json.dumps(item) + '\n')
        print(json.dumps(dict(resume_checkpoint=item)), flush=True)

    def finished(self, frame):
        # Keep the last two recovery states; the final native checkpoint is still
        # written by the original save_pretrained/finish_checkpoint code below.
        assert latest_header(self.out)['step'] == frame['steps']


def replace_once(source, before, after):
    assert source.count(before) == 1, f'native source anchor changed: {before[:90]}'
    return source.replace(before, after, 1)


def install(native, io, patch_record):
    """Only I/O/control-boundary edits to the pinned native functions."""
    native_path = Path(inspect.getfile(native))
    assert sha(native_path) == NATIVE_SHA, 'native trainer differs from pinned implementation'
    parse = inspect.getsource(native.parse_args)
    main = inspect.getsource(native.main)
    changed_parse = replace_once(parse,
        'if Path(a.out).exists() and not a.resume and os.environ.get("RANK", "0") == "0":',
        'if Path(a.out).exists() and not a.resume and not _p3r_io.can_resume(Path(a.out)) and os.environ.get("RANK", "0") == "0":')
    changed = replace_once(main, 'exist_ok=bool(a.resume)', 'exist_ok=bool(a.resume) or _p3r_io.can_resume(out_dir)')
    changed = replace_once(changed,
        'position = full_ft.load_resume(resume_dir, opt, sched, resume_args) if a.resume else None',
        'position = _p3r_io.restore(locals())')
    changed = replace_once(changed,
        '        for mb in range(start_mb if ep == start_epoch else 0, len(plan)):',
        '        _p3r_io.epoch_ready(locals())\n        for mb in range(start_mb if ep == start_epoch else 0, len(plan)):')
    changed = replace_once(changed, '                if step == steps: break',
        '                _p3r_io.boundary(locals())\n                if step == steps: break')
    changed = replace_once(changed, 'shutil.rmtree(resume_dir, ignore_errors=True)', '_p3r_io.finished(locals())')
    diff = ''.join(difflib.unified_diff((parse + main).splitlines(True),
                    (changed_parse + changed).splitlines(True), fromfile='pinned-native', tofile='resume-io-only'))
    patch_record = Path(patch_record); patch_record.parent.mkdir(parents=True, exist_ok=True)
    patch_record.write_text(diff, encoding='utf-8')
    native.__dict__['_p3r_io'] = io
    exec(compile(changed_parse + '\n' + changed, str(native_path) + ':resume-io-v1', 'exec'), native.__dict__)
    return hashlib.sha256(diff.encode()).hexdigest()
