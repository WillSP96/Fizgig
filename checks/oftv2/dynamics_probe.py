"""Full trainer child with opt-in loader/optimizer/correctness instrumentation.
No production monkeypatch is persisted; no model data is sent in report bundles.
"""
from __future__ import annotations
import argparse
import functools
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from dynamics_common import base_hash,hash_summary,tensor_hash,require


def install_serial_swap():
    # Diagnostic: order work on the submitting thread before its storage is reused.
    # Wait for the worker's copy event before proceeding. Intentionally sacrifices overlap.
    import torch
    from fizgig.modules.offloading import Offloader
    old=Offloader._submit_move_blocks
    def submit(self,blocks,src,dst):
        torch.cuda.synchronize(self.device)
        old(self,blocks,src,dst)
        self._wait_blocks_move(dst)
        torch.cuda.synchronize(self.device)
    Offloader._submit_move_blocks=submit
    print('[OFTv2 dynamics] serialized swap diagnosis; not a performance measurement',flush=True)


def install_fenced_swap():
    # Experimental hand-off: an event on the CALLER stream protects the layer
    # about to be evicted. Wait for prior copy completion before CPU staging reuse.
    # Unlike serialized swaps, do not wait in the caller for the next transfer.
    import torch
    from fizgig.modules.offloading import Offloader
    old=Offloader._submit_move_blocks
    def submit(self,blocks,src,dst):
        if not self.cuda_available:return old(self,blocks,src,dst)
        ready=torch.cuda.Event();ready.record(torch.cuda.current_stream(self.device))
        a,b=blocks[src],blocks[dst]
        dev=self.device.index if self.device.index is not None else torch.cuda.current_device()
        def move():
            torch.cuda.set_device(dev)
            ready.synchronize()
            self.stream.synchronize()
            done=self.swap_weight_devices(a,b)
            return src,dst,done
        if dst in self.futures:raise RuntimeError('Overlapping swap destination: '+str(dst))
        self.futures[dst]=self.thread_pool.submit(move)
    Offloader._submit_move_blocks=submit
    print('[OFTv2 dynamics] experimental caller-event/staging fence',flush=True)


def install_bf16_stream():
    import torch
    from fizgig.moss_image.driver import MOSSImageDriver
    from fizgig.oftv2.stream_probe import stream_dit
    def load(self,path,device):
        model,reader,dtype=stream_dit(self,path)
        with reader:
            for k in reader.keys():
                mod,_,leaf=k.rpartition('.')
                owner=model.get_submodule(mod) if mod else model
                # Preserve Parameter vs persistent buffer registration.
                t=reader.get_tensor(k,device=torch.device('cpu'),dtype=dtype).to(device)
                if leaf in owner._parameters:owner._parameters[leaf]=torch.nn.Parameter(t,requires_grad=False)
                elif leaf in owner._buffers:owner._buffers[leaf]=t
                else:raise ValueError('Unknown MOSS state tensor '+k)
        require(not any(p.is_meta for p in model.parameters()),'BF16 stream left meta parameter')
        print('[OFTv2 dynamics] BF16 tensor-by-tensor load completed',flush=True)
        return model.eval().requires_grad_(False)
    MOSSImageDriver.load_dit=load


def install_experimental_optimizers():
    from fizgig.oftv2 import trainer
    from dynamics_common import validate_extra_state
    orig_validate=trainer.validate;orig_state=trainer.validate_optimizer_state
    def validate(family,block_size,precision,swap,optimizer,ema,compile_blocks,init,resume,unsupported):
        return orig_validate(family,block_size,precision,swap,'adamw' if optimizer.lower() in ('muon','adafactor') else optimizer,ema,compile_blocks,init,resume,unsupported)
    def state(sd,optimizer,expected_updates=None):
        if optimizer.__class__.__name__ in ('BatchedMuon','Adafactor'):
            return validate_extra_state(sd,optimizer,expected_updates)
        return orig_state(sd,optimizer,expected_updates)
    trainer.validate=validate;trainer.validate_optimizer_state=state


def install_observation(out,trace,hash_base,metrics=False):
    import torch
    from safetensors.torch import save_file
    from fizgig.families.lora import FamilyLoRA
    from fizgig.training import optimizers
    from fizgig.moss_image.driver import MOSSImageDriver
    state={'trace':[],'inputs':[],'base':None,'optimizer':None,'updates':0,'microbatches':0,'update_metrics':[]}
    net=[None];original_base=[None]
    def write():
        p=out/'trace.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
    def drain(dit):
        off=getattr(dit,'offloader',None)
        if off:
            for i in list(off.futures):off._wait_blocks_move(i)
        torch.cuda.synchronize()
    def snapshot(label,grad):
        require(net[0] is not None,'Trace before adapter creation')
        sd={}
        for name,m in net[0].oftv2_adapters().items():
            t=m.weight.grad if grad else m.weight
            require(t is not None,'Missing gradient '+name)
            t=t.detach().cpu().contiguous();require(bool(torch.isfinite(t).all()),'Nonfinite snapshot '+name);sd[name]=t
        p=out/(label+'.safetensors');save_file(sd,str(p));state['trace'].append(label);write()
    old_add=FamilyLoRA.add_trainable
    def add(self,*args,**kwargs):
        ret=old_add(self,*args,**kwargs)
        if self.kind=='oftv2':
            net[0]=self
            if hash_base:
                drain(self.dit);original_base[0]=base_hash(self.dit);state['base']=hash_summary(original_base[0]);write()
                (out/'base_initial.json').write_text(json.dumps(original_base[0]),encoding='utf-8')
        return ret
    FamilyLoRA.add_trainable=add
    pending_metric={}
    if metrics:
        old_clip=torch.nn.utils.clip_grad_norm_
        def clip(params,max_norm,*args,**kwargs):
            value=old_clip(params,max_norm,*args,**kwargs)
            pending_metric.update(preclip_grad_norm=float(value),clip_limit=float(max_norm) if math.isfinite(float(max_norm)) else None)
            return value
        torch.nn.utils.clip_grad_norm_=clip
    def total_norm(tensors):
        return float(torch.stack([t.detach().norm() for t in tensors]).norm())
    old_create=optimizers.create_optimizer
    def create(*args,**kwargs):
        opt,label=old_create(*args,**kwargs)
        state['optimizer']=opt.__class__.__name__;state['optimizer_label']=label;write()
        def pre(opt,args,kwargs):
            if trace and state['updates']==0:snapshot('first_postclip_gradient',True)
            if metrics:
                require('preclip_grad_norm' in pending_metric,'Missing preclip norm')
                pending_metric['postclip_grad_norm']=total_norm([p.grad for g in opt.param_groups for p in g['params']])
        def post(opt,args,kwargs):
            state['updates']+=1
            if trace and state['updates']==1:snapshot('first_updated_weights',False)
            if metrics:
                pending_metric['weight_norm']=total_norm([p for g in opt.param_groups for p in g['params']]);pending_metric['update']=state['updates']
                require(all(v is None or math.isfinite(v) for v in pending_metric.values()),'Nonfinite dynamics metric')
                state['update_metrics'].append(dict(pending_metric));pending_metric.clear();write()
        # Hooks do not replace optimizer.step, so scheduler wrapping/resume remains normal.
        opt.register_step_pre_hook(pre);opt.register_step_post_hook(post)
        return opt,label
    optimizers.create_optimizer=create
    if trace:
        old_loss=MOSSImageDriver.training_loss
        def loss(self,dit,latents,cond,generator,**kwargs):
            if len(state['inputs'])<4:
                row={'latents':tensor_hash(latents),'cond':tensor_hash(cond['hidden_states']),
                     'rng':tensor_hash(generator.get_state()),'mask':tensor_hash(kwargs['loss_mask']) if kwargs.get('loss_mask') is not None else None}
                result=old_loss(self,dit,latents,cond,generator,**kwargs)
                row.update(loss=float(result[0].detach()),t=float(result[1]['t']));state['inputs'].append(row);write();return result
            return old_loss(self,dit,latents,cond,generator,**kwargs)
        MOSSImageDriver.training_loss=loss
        old_backward=torch.Tensor.backward
        def backward(self,*args,**kwargs):
            ret=old_backward(self,*args,**kwargs)
            if net[0] is not None:
                state['microbatches']+=1
                if state['microbatches']<=4:snapshot('backward_%02d'%state['microbatches'],True)
            return ret
        torch.Tensor.backward=backward
    def finish():
        require(net[0] is not None,'No OFTv2 network was trained')
        if hash_base:
            drain(net[0].dit);after=base_hash(net[0].dit);state['base_after']=hash_summary(after,original_base[0]);write()
            require(state['base_after']['match'],'Frozen base or quantization scales changed during training')
        write()
    return finish


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-script',required=True);p.add_argument('--observation-dir',type=Path,required=True)
    p.add_argument('--loader',choices=('standard','stream','bf16_stream'),default='standard');p.add_argument('--serial-swap',action='store_true');p.add_argument('--fenced-swap',action='store_true');p.add_argument('--trace',action='store_true');p.add_argument('--hash-base',action='store_true');p.add_argument('--metrics',action='store_true');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    a.observation_dir.mkdir(parents=True,exist_ok=True)
    require(not (a.serial_swap and a.fenced_swap),'Select only one swap experiment')
    if a.serial_swap:install_serial_swap()
    elif a.fenced_swap:install_fenced_swap()
    if a.loader=='stream':
        from portable_probe import install_stream
        install_stream()
    elif a.loader=='bf16_stream':install_bf16_stream()
    install_experimental_optimizers()
    from fizgig.oftv2 import trainer
    old_contract=trainer.contract
    def contract(net,**settings):
        return old_contract(net,**settings,qualification_only='gate4b3',qualification_loader=a.loader,
                            qualification_swap_mode='serialized' if a.serial_swap else 'fenced' if a.fenced_swap else 'normal')
    trainer.contract=contract
    finish=install_observation(a.observation_dir,a.trace,a.hash_base,a.metrics)
    script=Path(a.train_script).resolve(strict=True);args=a.args[1:] if a.args[:1]==['--'] else a.args
    sys.argv=[str(script),*args];sys.path.insert(0,str(script.parent))
    try:runpy.run_path(str(script),run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (0,None):raise
    finish()
    print('PASS_DYNAMICS_CHILD',flush=True)

if __name__=='__main__':main()
