"""Gate 4B2 experimental rotation-only compilation, isolated child process.
Never imported by production training. The existing block-swap compile guard stays on.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def polynomial(weight, indices, size):
    import torch
    upper = weight.new_zeros(weight.shape[0], size, size)
    upper[:, indices[0], indices[1]] = weight
    q = upper - upper.transpose(-1, -2)
    eye = torch.eye(size, device=q.device, dtype=q.dtype)
    q2 = q @ q
    q3 = q2 @ q
    q4 = q3 @ q
    return eye + 2*q + 2*q2 + 2*q3 + q4


def install(backend='inductor'):
    import torch
    from torch._dynamo.backends.registry import lookup_backend
    from fizgig.oftv2.rotation import OFTv2Rotation
    original = OFTv2Rotation.rotation
    compiler = lookup_backend(backend)
    counts = {'graphs': 0}
    def counted(gm, inputs):
        counts['graphs'] += 1
        print('[OFTv2 compile probe] graph '+str(counts['graphs']), flush=True)
        return compiler(gm, inputs)
    # Fail closed: no graph breaks or suppress_errors fallback. No CUDA graphs.
    torch._dynamo.config.suppress_errors = False
    compiled = torch.compile(polynomial, backend=counted, fullgraph=True, dynamic=False)
    def rotation(self, *, exact=False):
        if exact or not torch.is_grad_enabled():
            return original(self, exact=exact)
        if self.weight.dtype != torch.float32:
            raise RuntimeError('OFTv2 parameters must remain FP32')
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            return compiled(self.weight, self._indices, self.block_size)
    OFTv2Rotation.rotation = rotation
    return original, counts


def micro(backend='inductor'):
    import torch
    from torch.utils.checkpoint import checkpoint
    from fizgig.oftv2.rotation import OFTv2Rotation
    torch.manual_seed(42)
    device='cuda'
    original, counts = install(backend)
    results=[]
    try:
        for d in (3072,8192):
            for nonzero in (False,True):
                m=OFTv2Rotation(d,16,device=device)
                with torch.no_grad():
                    if nonzero: m.weight.normal_(0,.002)
                for tokens in (64,128,64):
                    x=torch.randn(1,tokens,d,device=device,dtype=torch.bfloat16,requires_grad=True)
                    target=torch.randn_like(x)
                    def go():
                        y=checkpoint(m,x,use_reentrant=False)
                        loss=(y.float()*target.float()).mean()
                        return y.detach(),torch.autograd.grad(loss,(m.weight,x))
                    # Check same activation and weight gradients, including identity initialization.
                    patched=OFTv2Rotation.rotation
                    OFTv2Rotation.rotation=original
                    try: y0,g0=go()
                    finally: OFTv2Rotation.rotation=patched
                    start=time.perf_counter(); y1,g1=go(); torch.cuda.synchronize()
                    torch.testing.assert_close(y1,y0,rtol=.02,atol=.016)
                    for a,b in zip(g1,g0):
                        torch.testing.assert_close(a,b,rtol=.04,atol=2e-6)
                        if not torch.isfinite(a).all(): raise RuntimeError('Nonfinite compiled gradient')
                        if ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12)).item() > .03:
                            raise RuntimeError('Compiled gradient relative error exceeds 3%')
                    results.append({'dimension':d,'nonzero':nonzero,'tokens':tokens,'seconds':time.perf_counter()-start,
                                    'weight_gradient_relative_error':((g1[0]-g0[0]).norm()/g0[0].norm().clamp_min(1e-12)).item()})
        if not 1 <= counts['graphs'] <= 4: raise RuntimeError(f'Unexpected graph count {counts}')
        print('[OFTv2 compile micro] '+json.dumps({'graphs':counts['graphs'],'cases':results},allow_nan=False),flush=True)
    finally: OFTv2Rotation.rotation=original


def main():
    p=argparse.ArgumentParser();p.add_argument('--micro',action='store_true');p.add_argument('--train-script');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    if a.micro: micro(); return
    if not a.train_script: p.error('specify --micro or --train-script')
    script=Path(a.train_script).resolve(strict=True)
    original,counts=install()
    from fizgig.oftv2.rotation import OFTv2Rotation
    args=a.args[1:] if a.args[:1]==['--'] else a.args
    sys.argv=[str(script),*args];sys.path.insert(0,str(script.parent))
    try:
        runpy.run_path(str(script),run_name='__main__')
    finally:
        OFTv2Rotation.rotation=original
        print('[OFTv2 compile graphs] '+json.dumps(counts),flush=True)


if __name__=='__main__': main()
