"""Deterministic test context only; never used by formal training or serving."""
from contextlib import contextmanager
import os


@contextmanager
def deterministic_diagnostic():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    previous=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark)
    stats=dict(deterministic_algorithms=True,cudnn_deterministic=True,cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
               cumsum_native_exemptions=0,formal_training_uses_this_context=False)
    class NativeCumsum(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            if func in (torch.ops.aten.cumsum.default,torch.ops.aten.cumsum.out):
                # PyTorch 2.6 has no declared deterministic CUDA cumsum. Keep
                # its original operator, dtype and autograd; do not substitute
                # a different reduction. Empirical bitwise checks remain strict.
                stats['cumsum_native_exemptions']+=1
                torch.use_deterministic_algorithms(False)
                try:return func(*args,**(kwargs or {}))
                finally:torch.use_deterministic_algorithms(True,warn_only=False)
            return func(*args,**(kwargs or {}))
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=False)
    try:
        with NativeCumsum():yield stats
    finally:
        torch.use_deterministic_algorithms(previous[0],warn_only=previous[1])
        torch.backends.cudnn.deterministic=previous[2];torch.backends.cudnn.benchmark=previous[3]
