"""Run the existing whole-host supervisor with separate kernel mount/PID sandboxes for its children."""
import argparse
import os
from pathlib import Path
import runpy
import sys

from p3f_common import ROOT


def mount_child():
    from fa_exp import security
    # Both namespace IDs must differ from the values recorded by the parent.
    for kind in ('mnt','pid'):
        if os.readlink('/proc/self/ns/'+kind)==os.environ['PAPER_PARENT_'+kind]:
            raise RuntimeError('missing namespace isolation')
    if Path(os.environ['PAPER_HIDDEN_PROBE']).exists() or (ROOT/'data/private_labels').exists():
        raise RuntimeError('private host path visible')
    def verify_mounts(paths, required=False):
        return 'bubblewrap_readonly_allowlist_and_private_pid_namespace'
    security.landlock_read_allowlist=verify_mounts
    sys.argv=sys.argv[2:]
    runpy.run_path(sys.argv[0],run_name='__main__')


def supervisor(plan, output, sha):
    from p5_fixed_requests_wholehost import supervise
    from fa_exp.io import read_json
    import run_p2
    spawn=run_p2.spawn
    probe=Path(__file__).resolve().parents[1]/'host_only_probe'
    probe.touch(exist_ok=True)
    project_python=(ROOT/'.venv-kev').resolve()
    native=(ROOT/'vendor/kev').resolve()
    ck=ROOT/'runs'/('p3_formal_v1_'+read_json(plan)['tag'])
    def sandboxed(args, **kwargs):
        command=['/usr/bin/bwrap','--die-with-parent','--unshare-user','--unshare-pid','--unshare-ipc',
                 '--ro-bind','/usr','/usr','--ro-bind','/etc','/etc','--ro-bind','/sys','/sys',
                 '--dev-bind','/dev','/dev','--proc','/proc','--tmpfs','/tmp','--dir','/tmp/home']
        for alias in ('bin','lib','lib64','sbin'):
            command+=['--symlink','usr/'+alias,'/'+alias]
        def bind(source, dest=None, writable=False):
            p=Path(source)
            command.extend(['--bind' if writable else '--ro-bind',str(p.resolve()),str(dest or p)])
        for p in [ROOT/'scripts',ROOT/'src',project_python,Path(sys.base_prefix),native]:
            bind(p)
        bind(project_python,ROOT/'.venv-kev')
        bind(native,ROOT/'vendor/kev')
        # A venv created by uv has a second absolute interpreter alias.
        python_cache=(ROOT/'.cache/python').resolve()
        bind(python_cache)
        bind(ROOT/'.cache/huggingface',ROOT/'.cache/huggingface')
        command+=['--tmpfs',str(ROOT/'.cache/tmp')]
        bind(ROOT/'data/splits/p3_formal_v1_freeze.json')
        if ck.exists():
            bind(ck)
        if str(args[1]).endswith('p3f_serve.py'):
            bind(ROOT/'models')
        else:
            bind(plan)
            bind(output,writable=True)
        kwargs['env'].update(HOME='/tmp/home',XDG_CACHE_HOME='/tmp/home',TRITON_CACHE_DIR='/tmp/triton',
                             PAPER_HIDDEN_PROBE=str(probe),
                             **{'PAPER_PARENT_'+k:os.readlink('/proc/self/ns/'+k) for k in ('pid','mnt')})
        return spawn(command+['--chdir',str(ROOT),'--',args[0],str(Path(__file__).resolve()),'child',*args[1:]],**kwargs)
    run_p2.spawn=sandboxed
    if os.getloadavg()[0]>max(2,(os.cpu_count() or 1)*.25):
        raise RuntimeError('host has significant CPU load')
    supervise(plan,output,sha)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':
        mount_child()
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('plan',type=Path);p.add_argument('output',type=Path);p.add_argument('sha')
        a=p.parse_args()
        supervisor(a.plan.resolve(),a.output.resolve(),a.sha)
