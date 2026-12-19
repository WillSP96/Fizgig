"""Explicit OFTv2-only numerical policy; scoped to one training invocation."""
from contextlib import contextmanager, nullcontext
from functools import wraps
import inspect
import os

BACKENDS = ('auto', 'math', 'flash', 'cudnn', 'efficient')
LOADERS = ('stream', 'standard')

@contextmanager
def execution(backend, strict, full_fp32=False):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from fizgig.moss_image import model
    if backend not in BACKENDS:
        raise ValueError('Invalid OFTv2 attention backend')
    old_env = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    configure = strict and old_env not in (':4096:8', ':16:8')
    if configure and torch.cuda.is_initialized():
        raise RuntimeError('Strict OFTv2 requires CUBLAS_WORKSPACE_CONFIG before CUDA initialization')
    old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
           torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32)
    selected = {'math': SDPBackend.MATH, 'flash': SDPBackend.FLASH_ATTENTION,
                'cudnn': SDPBackend.CUDNN_ATTENTION, 'efficient': SDPBackend.EFFICIENT_ATTENTION}.get(backend)
    old_masked = model.sdpa_kernel
    try:
        if configure:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        if strict:
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
        if full_fp32:
            torch.backends.cuda.matmul.allow_tf32 = False
        if selected is not None:
            # MOSS's masked attention has an inner SDPA context; force it too.
            model.sdpa_kernel = lambda *a, **kw: sdpa_kernel([selected])
        with sdpa_kernel([selected]) if selected is not None else nullcontext():
            yield
    finally:
        model.sdpa_kernel = old_masked
        if strict:
            torch.use_deterministic_algorithms(old[0], warn_only=old[1])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[2:4]
        if strict or full_fp32:
            torch.backends.cuda.matmul.allow_tf32 = old[4]
        if old_env is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = old_env


def scoped_train(fn):
    sig = inspect.signature(fn)
    @wraps(fn)
    def run(*args, **kwargs):
        bound = sig.bind(*args, **kwargs); bound.apply_defaults()
        b = bound.arguments
        if b['network_type'] != 'oftv2':
            return fn(*args, **kwargs)
        with execution(b['oftv2_attention'], b['oftv2_deterministic'], b.get('oftv2_compute') != 'bf16'):
            return fn(*args, **kwargs)
    return run
