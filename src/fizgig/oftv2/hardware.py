"""Local hardware qualification, deliberately separate from the pure planner."""
from __future__ import annotations
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess

logger = logging.getLogger(__name__)
GIB=2**30


def inventory():
    import torch
    if not torch.cuda.is_available():
        raise ValueError('OFTv2 requires a supported GPU; CUDA/ROCm unavailable')
    index=torch.cuda.current_device()
    p=torch.cuda.get_device_properties(index)
    try:
        native=bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        native=bool(torch.cuda.is_bf16_supported()) and (bool(torch.version.hip) or p.major>=8)
    return {'name':p.name,'device_index':index,'uuid':str(getattr(p,'uuid','') or ''),
            'capability':list(torch.cuda.get_device_capability(index)), 'total_bytes':p.total_memory,
            'native_bf16':native,'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'hip':torch.version.hip,'os':platform.platform(),'python':platform.python_version(),
            'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES',''),
            'allocator':os.environ.get('PYTORCH_ALLOC_CONF',os.environ.get('PYTORCH_CUDA_ALLOC_CONF',''))}


def _unsupported_int8(exc):
    """Only a kernel capability failure permits Auto to select another precision."""
    import torch

    message = str(exc).lower()
    fatal = ("out of memory", "illegal memory", "device-side assert", "internal assert",
             "driver", "allocator", "launch failure")
    if isinstance(exc, torch.OutOfMemoryError) or any(reason in message for reason in fatal):
        return False
    unsupported = ("not implemented", "not supported", "unsupported", "no kernel image",
                   "could not run 'aten::_int_mm", "cublas_status_not_supported")
    return isinstance(exc, NotImplementedError) or any(reason in message for reason in unsupported)


def probe_int8():
    """Probe actual operation on the current device, not architecture marketing names.
    No fallback on allocator/driver failures; unsupported kernel returns False.
    """
    import torch
    if not hasattr(torch,'_int_mm'):
        return False,'torch._int_mm unavailable'
    try:
        with torch.no_grad():
            for m,k,n in ((64,3072,3072),(64,3072,16384),(64,8192,3072)):
                a=torch.ones((m,k),dtype=torch.int8,device='cuda')
                w=torch.ones((n,k),dtype=torch.int8,device='cuda')
                try:
                    y = torch._int_mm(a, w.t())
                except RuntimeError as exc:
                    if _unsupported_int8(exc):
                        return False, str(exc)[:500]
                    raise
                if y.dtype!=torch.int32 or y.shape!=(m,n) or not bool((y==k).all()):
                    return False,'incorrect INT8 probe result'
                del a,w,y
            torch.cuda.synchronize()
        return True,'representative INT8 shapes passed'
    finally:
        torch.cuda.empty_cache()


def driver_version():
    try:
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=5,stderr=subprocess.DEVNULL).splitlines()
        return sorted(set(s.strip() for s in rows if s.strip()))
    except (OSError,subprocess.SubprocessError):
        return []


def fingerprint():
    h=inventory();h['driver']=driver_version()
    from importlib.metadata import version,PackageNotFoundError
    h['dependencies']={}
    for name in ('bitsandbytes','triton','triton-windows','safetensors','torchvision','xformers','flash-attn'):
        try:h['dependencies'][name]=version(name)
        except PackageNotFoundError:pass
    root=Path(__file__).resolve().parents[1]
    digest=hashlib.sha256()
    # Changes in the trainer, rotation, base model, loader or kernels invalidate timing hints.
    for name in ('oftv2/planner.py','oftv2/hardware.py','oftv2/rotation.py','oftv2/trainer.py','families/train.py','families/lora.py','families/quant.py','moss_image/model.py','moss_image/driver.py','modules/int8_train.py','modules/offloading.py'):
        digest.update(name.encode());digest.update((root/name).read_bytes().replace(b'\r\n',b'\n'))
    h['code_sha256']=digest.hexdigest()
    return h


def scope(model, shapes, block_size, optimizer, ema):
    p=Path(model).resolve(strict=True);s=p.stat()
    return {'model':{'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns},
            'shapes':sorted([list(x) for x in set(tuple(x) for x in shapes)]),
            'block_size':block_size,'optimizer':str(optimizer).lower(),'ema':float(ema or 0),
            'batch':1,'checkpointing':'full','compile':'off','preview':False}


def load_measurements(path, actual_fingerprint, actual_scope):
    """Exact-match local profile. Reject invalid, stale or unqualified records as a whole."""
    if not path:return [],'no profile requested'
    try:
        if Path(path).stat().st_size>2_000_000: raise ValueError('profile too large')
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if d['schema']!=1 or d['fingerprint']!=actual_fingerprint:return [],'hardware/software profile mismatch'
        records=[]; seen=set()
        for group in d['groups']:
            if group['scope']!=actual_scope:continue
            for item in group['candidates']:
                p,n=item['precision'],item['swap'];demand=item['demand_gib'];speed=item['seconds_per_step']
                if (p not in ('int8','bf16') or type(n) is not int or not 0<=n<=40 or (p,n) in seen
                    or item['status']!='HEADROOM_PASS' or not math.isfinite(demand) or demand<=0
                    or not math.isfinite(speed) or speed<=0):raise ValueError('invalid calibration entry')
                seen.add((p,n));records.append({'precision':p,'swap':n,'demand_gib':demand,'seconds_per_step':speed})
        return records,'matching local profile' if records else 'no matching calibrated training scope'
    except (OSError,ValueError,TypeError,KeyError,OverflowError) as exc:
        return [],'ignored invalid calibration profile: '+str(exc)


def ram_info():
    try:
        import psutil
        vm=psutil.virtual_memory()
        return {'total_gib':vm.total/GIB,'available_gib':vm.available/GIB}
    except (ImportError,OSError,RuntimeError):return None
