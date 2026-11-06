"""Bounded direct lab158->lab157 copy, with no CUDA allocation."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

ROOT = Path('/home/fangc/failure-attribution-p2-20261104')
TEMP = ROOT / '.cache/migration_lab157'
SSH = ['ssh', '-i', str(TEMP / 'transfer_ed25519'), '-o', 'BatchMode=yes',
       '-o', 'IdentitiesOnly=yes', '-o', 'ConnectTimeout=12',
       '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlgorithms=ssh-ed25519',
       '-o', 'UserKnownHostsFile=' + str(TEMP / 'known_hosts')]


def state(status, **kw):
    value = dict(status=status, observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 pid=os.getpid(), gpu_used=False, **kw)
    tmp = TEMP / 'transfer_status.tmp'
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, TEMP / 'transfer_status.json')


def run():
    active = None
    def stop(sig, frame):
        raise SystemExit(f'transfer signal {sig}')
    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, stop)
    try:
        state('copying')
        base = ['nice', '-n', '10', 'ionice', '-c', '2', '-n', '7', 'rsync',
                '-e', shlex.join(SSH), '--bwlimit=65536']
        commands = [base + ['-rt', 'fangc@10.103.10.158:results/p3_formal_v1/migration_lab157/transfer_paths.txt',
                            str(TEMP / 'transfer_paths.txt')],
                    base + ['-ar', '--no-owner', '--no-group', '--stats',
                            '--exclude=__pycache__/', '--exclude=*.pyc',
                            '--files-from=' + str(TEMP / 'transfer_paths.txt'),
                            'fangc@10.103.10.158:./', str(ROOT) + '/']]
        with (TEMP / 'rsync.log').open('ab') as log:
            for command in commands:
                active = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active.wait(timeout=5400)
                assert active.returncode == 0, f'rsync exit {active.returncode}; see rsync.log'
        state('copied_pending_hash_verification')
    except BaseException as error:
        state('stopped_with_error', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    a = p.parse_args()
    if a.run:
        run()
    else:
        assert not (TEMP / 'transfer_status.json').exists(), 'inspect previous transfer before explicit recovery'
        with (TEMP / 'transport.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--run'],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        print(json.dumps(dict(pid=child.pid, gpu_used=False, direct_lan_copy=True)))
