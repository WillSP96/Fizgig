"""Isolated optional experiment child; no production toggles are enabled here."""
from __future__ import annotations
import argparse
import functools
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def install_checkpoint_experiment(mode):
    import torch
    from fizgig.families.lora import FamilyLoRA
    from fizgig.moss_image import model
    from fizgig.oftv2 import trainer
    from fizgig.families import compile as compiler
    original=FamilyLoRA.add_trainable
    old_checkpoint=model.checkpoint
    old_contract=trainer.contract
    skip=set()
    def checkpoint(fn,*args,**kwargs):
        if id(fn) in skip:return fn(*args)
        return old_checkpoint(fn,*args,**kwargs)
    def add(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        dit=self.dit
        if dit.blocks_to_swap:raise RuntimeError('Resident-only checkpoint/compile experiment cannot swap')
        if mode in ('partial6','off'):
            skip.update(id(x) for x in (dit.layers[-6:] if mode=='partial6' else dit.layers))
            model.checkpoint=checkpoint
            print('[OFTv2 portable] uncheckpointed blocks: '+str(len(skip)),flush=True)
        elif mode=='full_compile':
            # Existing upstream guard is retained. Fail rather than report an eager fallback as compilation.
            compiler.compile_blocks(dit,dit.layers,0,boundary='outside',fullgraph=True)
            if not all(getattr(x,'_handles_checkpointing',False) for x in dit.layers):
                raise RuntimeError('Full-block compiler unavailable; no compiled trial')
            torch._dynamo.config.suppress_errors=False
            print('[OFTv2 portable] compiled resident blocks: '+str(len(dit.layers)),flush=True)
        return result
    def contract(net,**settings):return old_contract(net,**settings,qualification_only=mode)
    FamilyLoRA.add_trainable=add;trainer.contract=contract


def install_stream():
    from fizgig.moss_image.driver import MOSSImageDriver
    from fizgig.families import quant
    from fizgig.oftv2.stream_probe import stream_dit
    # Test the exact upstream stream path, regardless of physical RAM, in this child only.
    MOSSImageDriver.stream_dit=stream_dit
    quant._ram_short=lambda driver,path: True
    print('[OFTv2 portable] forced single-file stream load experiment',flush=True)


def install_profiler():
    import torch
    from fizgig.moss_image.driver import MOSSImageDriver
    from fizgig.moss_image import model
    from fizgig.oftv2.rotation import OFTv2Rotation
    from fizgig.modules.int8_train import _Int8FrozenLinear
    from fizgig.modules.offloading import ModelOffloader
    profile=None;steps=0
    def ranged(fn,name):
        @functools.wraps(fn)
        def call(*args,**kw):
            if profile is None:return fn(*args,**kw)
            with torch.profiler.record_function(name):return fn(*args,**kw)
        return call
    for cls,attr,name in [(OFTv2Rotation,'rotation','oft/rotation_construction'),(OFTv2Rotation,'forward','oft/rotation_application_inclusive'),
                          (ModelOffloader,'wait_for_block','oft/swap_wait'),(ModelOffloader,'submit_move_blocks_forward','oft/swap_submit'),
                          (MOSSImageDriver,'training_loss','oft/loss_forward'),(torch.optim.AdamW,'step','oft/optimizer_step')]:
        setattr(cls,attr,ranged(getattr(cls,attr),name))
    for attr in ('forward','backward'):
        setattr(_Int8FrozenLinear,attr,staticmethod(ranged(getattr(_Int8FrozenLinear,attr),'oft/int8_'+attr)))
    old_ck=model.checkpoint
    def checkpoint(fn,*args,**kw):
        if profile is not None and not kw.get('use_reentrant',True) and 'context_fn' not in kw:
            kw['context_fn']=lambda:(torch.profiler.record_function('oft/checkpoint_forward'),torch.profiler.record_function('oft/checkpoint_recompute'))
        return old_ck(fn,*args,**kw)
    model.checkpoint=checkpoint
    old_policy=MOSSImageDriver.step_policy
    def policy(self,*args,**kw):
        nonlocal steps,profile
        steps+=1
        if steps==11:
            profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False)
            profile.__enter__()
        elif steps==13 and profile is not None:
            p=profile;profile=None;p.__exit__(None,None,None)
            events=[]
            for e in p.key_averages():
                if e.key.startswith('oft/') or any(s in e.key.lower() for s in ('memcpy','scaled_dot_product','gemm','matmul','bmm','int_mm')):
                    events.append({'name':e.key,'count':e.count,'cpu_total_us':e.cpu_time_total,'cpu_self_us':e.self_cpu_time_total,
                                   'device_total_us':getattr(e,'device_time_total',0),'device_self_us':getattr(e,'self_device_time_total',0)})
            print('[OFTv2 portable profile] '+json.dumps({'steps':[11,12],'events':events},allow_nan=False),flush=True)
        return old_policy(self,*args,**kw)
    MOSSImageDriver.step_policy=policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=('profile','stream','partial6','off','full_compile'));p.add_argument('--train-script',required=True);p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    if a.mode=='stream':install_stream()
    elif a.mode=='profile':install_profiler()
    else:install_checkpoint_experiment(a.mode)
    script=Path(a.train_script).resolve(strict=True);args=a.args[1:] if a.args[:1]==['--'] else a.args
    sys.argv=[str(script),*args];sys.path.insert(0,str(script.parent))
    try:runpy.run_path(str(script),run_name='__main__')
    finally:
        if a.mode=='full_compile':
            from torch._dynamo.utils import counters
            print('[OFTv2 portable compiler] '+json.dumps({k:dict(v) for k,v in counters.items()},default=str),flush=True)

if __name__=='__main__':main()
