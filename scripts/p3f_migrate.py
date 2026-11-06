"""Audited transport/recovery only; never changes the frozen P3 model protocol."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from fa_exp.io import digest, read_json, sha256_file, write_json
from p3f_common import OUT, checkpoint, frozen

AUDIT = OUT / 'migration_lab157'
KEYDIR = ROOT / '.cache/migration_lab157'
PROTOCOL = '7ad62ef39c47349ddb05ba188d7a11e0175d6b2366321ff13f87d2399f34015b'
TAG = 'lr1e-5_s42'
COMMENT = 'p3-formal-transfer-lab157-20261106'
SOURCE_KEY = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJxmycgjGrKGu1G7tCsbysCSK77FdyYSwRoB03XZdeUX'
TOP = ['src', 'scripts', 'tests', 'configs', 'data', 'vendor', 'reports', 'results',
       'README.md', 'pyproject.toml', '.gitignore', '.gitattributes', '.git', 'models',
       'runs/p3_formal_v1_' + TAG, '.venv-p2', '.cache/python',
       '.cache/huggingface/hub/models--jaredpalmer--kev-4b',
       '.cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base']


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def checked():
    f = frozen()
    assert digest(f) == PROTOCOL
    trained = read_json(OUT / 'training' / TAG / 'completed.json')
    assert trained['protocol_hash'] == PROTOCOL
    assert trained['records_seen'] == 1181 and trained['optimizer_steps'] == 148
    for name, key in [('adapter_model.safetensors', 'adapter_sha256'), ('head.pt', 'head_sha256')]:
        assert sha256_file(checkpoint(TAG) / name) == trained[key]
    assert not (OUT / 'heldout_gate.json').exists()
    return f


def files():
    def visit(p):
        if '__pycache__' in p.parts or p.suffix == '.pyc' or AUDIT == p or AUDIT in p.parents:
            return
        if p.is_symlink() or p.is_file():
            yield p
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                yield from visit(child)
    for name in TOP:
        p = ROOT / name
        assert p.exists(), name
        yield from visit(p)


def capture():
    checked()
    status = read_json(OUT / 'status.json')
    assert status['status'] == 'stopped_with_error'
    assert status['completed_phases'] == ['train/' + TAG]
    assert not read_json(OUT / 'gpu_after.json')['own_live_children']
    assert not list((OUT / 'evaluation').rglob('predictions.jsonl'))
    AUDIT.mkdir(parents=True, exist_ok=True)
    dest = AUDIT / 'source_files.json'
    assert not dest.exists(), 'source migration manifest is immutable'
    entries = []
    for p in files():
        rel = p.relative_to(ROOT).as_posix()
        if p.is_symlink():
            assert p.resolve().exists(), f'broken link: {rel}'
            entries.append(dict(path=rel, link=os.readlink(p)))
        else:
            entries.append(dict(path=rel, bytes=p.stat().st_size, sha256=sha256_file(p)))
    result = dict(source_host='lab158', destination_host='lab157', absolute_root=str(ROOT),
                  protocol_hash=PROTOCOL, captured_utc=utc(), files=entries,
                  reused_training_tag=TAG, status=status,
                  bytes=sum(e.get('bytes', 0) for e in entries))
    write_json(dest, result)
    (AUDIT / 'transfer_paths.txt').write_text('\n'.join(TOP) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='captured_actual_source', files=len(entries), bytes=result['bytes'],
                          manifest_sha256=sha256_file(dest), protocol_hash=PROTOCOL)))


def verify():
    manifest = read_json(AUDIT / 'source_files.json')
    assert str(ROOT) == manifest['absolute_root'] and manifest['protocol_hash'] == PROTOCOL
    for item in manifest['files']:
        p = ROOT / item['path']
        assert not Path(item['path']).is_absolute() and '..' not in Path(item['path']).parts
        if 'link' in item:
            assert p.is_symlink() and os.readlink(p) == item['link'] and p.resolve().exists(), item['path']
        else:
            assert p.is_file() and not p.is_symlink() and p.stat().st_size == item['bytes'], item['path']
            assert sha256_file(p) == item['sha256'], item['path']
    checked()
    result = dict(status='passed_full_migration_hash_check', host=socket.gethostname(),
                  destination_alias='lab157', files=len(manifest['files']), bytes=manifest['bytes'],
                  protocol_hash=PROTOCOL, source_manifest_sha256=sha256_file(AUDIT / 'source_files.json'),
                  reused_checkpoint=TAG, checked_utc=utc(), frozen_protocol_changed=False)
    write_json(AUDIT / 'verified.json', result)
    print(json.dumps(result))


def recover_empty_dev():
    """Archive the interrupted load; refuse recovery if any inference was attempted."""
    checked()
    assert read_json(AUDIT / 'verified.json')['status'] == 'passed_full_migration_hash_check'
    marker = AUDIT / 'recovery.json'
    assert not marker.exists()
    failed = OUT / 'evaluation' / TAG / 'dev'
    assert {p.name for p in failed.iterdir()} == {'server.log'}
    assert (failed / 'server.log').stat().st_size == 0
    assert not list((OUT / 'evaluation').rglob('predictions.jsonl'))
    saved = AUDIT / 'lab158_interrupted_dev'
    assert not saved.exists() and failed.resolve().is_relative_to(OUT.resolve())
    for name in ['status.json', 'launch.json', 'supervisor.log', 'gpu_before.json', 'gpu_after.json', 'native_contract.json']:
        source = OUT / name
        if source.exists():
            shutil.copy2(source, AUDIT / ('lab158_' + name))
    shutil.move(str(failed), str(saved))
    result = dict(status='ready_to_resume_unattempted_dev', observed_utc=utc(), protocol_hash=PROTOCOL,
                  reused_training_tag=TAG, records_seen=1181, optimizer_steps=148,
                  archived_empty_model_load=str(saved.relative_to(ROOT)), prior_predictions=0,
                  retrained_completed_checkpoint=False, actual_host='lab157', physical_gpu=0,
                  frozen_host_field_retained_as_original_preregistration='lab158')
    write_json(marker, result)
    print(json.dumps(result))


def key():
    KEYDIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(KEYDIR, 0o700)
    p = KEYDIR / 'transfer_ed25519'
    if not p.exists():
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', COMMENT, '-f', str(p)], check=True)
    (KEYDIR / 'known_hosts').write_text('10.103.10.158 ' + SOURCE_KEY + '\n')
    print((p.with_suffix('.pub')).read_text().strip())


def authorize(public):
    assert public.startswith('ssh-ed25519 ') and public.endswith(' ' + COMMENT)
    assert len(public.split()) == 3 and '\n' not in public
    auth = Path.home() / '.ssh/authorized_keys'
    original = auth.read_bytes()
    assert COMMENT.encode() not in original
    expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)
    line = (f'restrict,from="10.103.10.157",expiry-time="{expiry.strftime("%Y%m%d%H%M%SZ")}",'
            f'command="/usr/bin/rrsync -ro {ROOT}" ' + public + '\n')
    AUDIT.mkdir(parents=True, exist_ok=True)
    write_json(AUDIT / 'temporary_transfer_auth.json', dict(line=line, expires_utc=expiry.isoformat(),
               original_sha256=hashlib.sha256(original).hexdigest(), original_had_newline=original.endswith(b'\n')))
    with auth.open('ab') as stream:
        stream.write((b'' if original.endswith(b'\n') else b'\n') + line.encode())
    with (AUDIT / 'auth_expiry.log').open('ab') as log:
        guard = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'auth-guard'],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    print(json.dumps(dict(status='temporary_read_only_transfer_authorized', expires_utc=expiry.isoformat(),
                          cleanup_pid=guard.pid, gpu_used=False)))


def revoke():
    item = read_json(AUDIT / 'temporary_transfer_auth.json')
    auth = Path.home() / '.ssh/authorized_keys'
    original = auth.read_bytes()
    line = item['line'].encode()
    assert original.count(line) <= 1
    if line in original:
        remaining = original.replace(line, b'')
        if not item['original_had_newline'] and hashlib.sha256(remaining[:-1]).hexdigest() == item['original_sha256']:
            remaining = remaining[:-1]
        auth.write_bytes(remaining)
    write_json(AUDIT / 'temporary_auth_removed.json', dict(removed_utc=utc(),
               original_authorized_keys_restored=sha256_file(auth) == item['original_sha256'],
               unrelated_authorizations_preserved=True))
    print(json.dumps(read_json(AUDIT / 'temporary_auth_removed.json')))


def auth_guard():
    item = read_json(AUDIT / 'temporary_transfer_auth.json')
    deadline = datetime.datetime.fromisoformat(item['expires_utc'])
    while datetime.datetime.now(datetime.timezone.utc) < deadline:
        if (AUDIT / 'temporary_auth_removed.json').exists():
            return
        time.sleep(15)
    revoke()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['capture', 'verify', 'recover-empty-dev', 'key', 'authorize', 'revoke', 'auth-guard'])
    p.add_argument('--public-key')
    a = p.parse_args()
    if a.mode == 'authorize':
        authorize(a.public_key)
    else:
        {'capture': capture, 'verify': verify, 'recover-empty-dev': recover_empty_dev,
         'key': key, 'revoke': revoke, 'auth-guard': auth_guard}[a.mode]()
