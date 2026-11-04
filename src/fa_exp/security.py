"""Read isolation for inference. Linux additionally uses kernel Landlock."""
import ctypes
import os
from pathlib import Path
import sys


def install_audit_guard(root, allow_subprocess=False):
    root = Path(root).resolve()
    blocked = [root/p for p in ("data/private_labels", "data/raw", "vendor/who_when", "vendor/whowhen_pro", "reports")]
    def audit(event, args):
        if event in {"open", "os.listdir", "os.scandir"} and args and isinstance(args[0], (str,bytes,os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            if any(p==b or b in p.parents for b in blocked) or p.name=="scored_predictions.jsonl":
                raise PermissionError("inference cannot access private labels, raw sources, or scored reports")
        if not allow_subprocess and event in {"subprocess.Popen", "os.system", "os.exec"}:
            raise PermissionError("inference cannot spawn an unsandboxed subprocess")
    sys.addaudithook(audit)


def landlock_read_allowlist(paths, required=False):
    """Restrict all subsequent file reads, including native extension reads.

    No administrator rights or system configuration changes. Linux >=5.13.
    This policy restricts reads only; write rights are not handled.
    Existing stdin/out/err are unaffected. This is a read isolation boundary.
    """
    if not sys.platform.startswith("linux"):
        if required:
            raise RuntimeError("kernel read isolation requires Linux/WSL2")
        return "python_audit_only"
    libc = ctypes.CDLL(None, use_errno=True)
    # x86_64/aarch64 Linux syscall numbers.
    create, add, restrict = 444, 445, 446
    abi = libc.syscall(create, 0, 0, 1)
    if abi < 1:
        if required:
            raise OSError(ctypes.get_errno(), "Landlock unavailable")
        return "python_audit_only"
    read_file, read_dir = 1<<2, 1<<3
    handled = ctypes.c_uint64(read_file|read_dir)
    ruleset = libc.syscall(create, ctypes.byref(handled), ctypes.sizeof(handled), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "Landlock create")
    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access",ctypes.c_uint64),("parent_fd",ctypes.c_int32)]
    try:
        for name in paths:
            p = Path(name).resolve()
            if not p.exists():
                continue
            fd = os.open(str(p),os.O_PATH|os.O_CLOEXEC)
            try:
                rule = Rule(read_file|(read_dir if p.is_dir() else 0), fd)
                if libc.syscall(add,ruleset,1,ctypes.byref(rule),0):
                    raise OSError(ctypes.get_errno(), f"Landlock add {p}")
            finally:
                os.close(fd)
        if libc.prctl(38,1,0,0,0):  # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(),"no_new_privs")
        if libc.syscall(restrict,ruleset,0):
            raise OSError(ctypes.get_errno(),"Landlock restrict")
    finally:
        os.close(ruleset)
    return f"landlock_abi_{abi}"


def system_read_paths():
    return [sys.prefix,sys.base_prefix,"/usr","/lib","/lib64","/etc","/dev","/proc","/sys"]
