"""Observation-only wrapper around the actual production trainer. No loader/optimizer patches."""
from pathlib import Path
import argparse, json, sys, os
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from dynamics_common import require,tensor_hash,base_hash,hash_summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--obs',required=True,type=Path);p.add_argument('--trace',action='store_true');p.add_argument('--fail-preview',action='store_true');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    a.obs.mkdir(parents=True,exist_ok=True)
    args=a.args[1:] if a.args and a.args[0]=='--' else a.args
    # Set before importing torch or CUDA clients. The production trainer owns all policy.
    if '--oftv2_deterministic' in args:os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    from dynamics_probe import install_observation
    from r1_probe import state_fingerprints
    from fizgig.training import optimizers
    from fizgig.families import train
    from fizgig.families.lora import FamilyLoRA
    from fizgig.moss_image.driver import MOSSImageDriver
    from safetensors.torch import load_file
    opt_ref=[None];net_ref=[None];report={'restored_raw':False,'restored_optimizer':False,'previews':[],'mask_calls':0}
    def write():
        path=a.obs/'production.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(path)
    old_load=FamilyLoRA.load_trainable
    def load(self,path,*args,**kwargs):
        ret=old_load(self,path,*args,**kwargs)
        if self.kind=='oftv2':
            saved=load_file(str(path));actual={k+'.oft_R.weight':m.weight.detach().cpu() for k,m in self.oftv2_adapters().items()}
            require(set(saved)==set(actual) and all(torch.equal(saved[k],actual[k]) for k in saved),'Restored raw mismatch')
            report['restored_raw' if Path(path).name=='lora.safetensors' else 'initialized_weights']=True;write()
        return ret
    FamilyLoRA.load_trainable=load
    old_create=optimizers.create_optimizer
    def create(*args,**kwargs):
        opt,label=old_create(*args,**kwargs);opt_ref[0]=opt;old=opt.load_state_dict
        def restore(sd):
            fingerprints=state_fingerprints(sd);ret=old(sd)
            require(fingerprints==state_fingerprints(opt.state_dict()),'Restored optimizer tensors mismatch')
            # Prodigy's learned rate and counter reside in the parameter group, not moment tensors.
            require([{k:v for k,v in g.items() if k!='params'} for g in sd['param_groups']]==[{k:v for k,v in g.items() if k!='params'} for g in opt.state_dict()['param_groups']],'Restored optimizer group mismatch')
            report['restored_optimizer']=True;write();return ret
        opt.load_state_dict=restore;return opt,label
    optimizers.create_optimizer=create
    old_loss=MOSSImageDriver.training_loss
    def loss(self,dit,latents,cond,generator,**kwargs):
        mask=kwargs.get('loss_mask')
        if mask is not None:
            require(torch.isfinite(mask).all() and mask.min()<mask.max(),'Invalid/nonvarying loss mask');report['mask_calls']+=1
        return old_loss(self,dit,latents,cond,generator,**kwargs)
    MOSSImageDriver.training_loss=loss
    def weights(net):return [tensor_hash(p) for p in net.parameters()]
    def drain(dit):
        off=getattr(dit,'offloader',None)
        if off:
            for i in list(off.futures):off._wait_blocks_move(i)
        torch.cuda.synchronize()
    old_render=train._render_previews
    fail_preview=a.fail_preview
    def render(driver,dit,net,*args,**kwargs):
        drain(dit);raw=weights(net);base=base_hash(dit);training=dit.training;ema=kwargs.get('ema');opt=opt_ref[0]
        moments=state_fingerprints(opt.state_dict()) if opt and opt.state else None
        shadow=[tensor_hash(t) for t in ema.state_dict()['shadow']] if ema is not None else None
        record={'epoch':int(args[3]),'ema':ema is not None,'raw_match':False,'frozen_match':False,'optimizer_match':False,'ema_match':False,'training_mode_match':False}
        # Verify actual EMA tensors are used during generation, not just swapped back afterward.
        old_generate=driver.generate;calls=[]
        def generate(*a,**kw):
            calls.append(weights(net)==(shadow if shadow is not None else raw))
            if fail_preview:raise torch.OutOfMemoryError('Injected Gate 4C preview OOM')
            return old_generate(*a,**kw)
        driver.generate=generate
        try:
            paths=old_render(driver,dit,net,*args,**kwargs);record['images']=len(paths)
            from PIL import Image
            for path in paths:
                with Image.open(path) as im:im.verify()
        finally:
            driver.generate=old_generate;drain(dit)
            record.update(raw_match=weights(net)==raw,frozen_match=base_hash(dit)==base,optimizer_match=(state_fingerprints(opt.state_dict()) if opt and opt.state else None)==moments,ema_match=([tensor_hash(t) for t in ema.state_dict()['shadow']] if ema is not None else None)==shadow,training_mode_match=dit.training==training,render_weights_match=bool(calls) and all(calls))
            report['previews'].append(record);write()
            require(all(record[k] for k in ('raw_match','frozen_match','optimizer_match','ema_match','training_mode_match','render_weights_match')),'Preview state changed')
        return paths
    train._render_previews=render
    finish=install_observation(a.obs,a.trace,True,False)
    sys.argv=[str(ROOT/'src/fizgig/families/train.py'),*args]
    try:
        train.main()
    except SystemExit as e:
        if e.code not in (None,0):raise
    finish();write();print('PASS_GATE4C_PRODUCTION_CHILD',flush=True)

if __name__=='__main__':main()
