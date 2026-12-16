"""Isolated full-model R4B qualification children; uses production training and forward paths."""
from __future__ import annotations
import argparse, json, math, sys, os, gc
from pathlib import Path
from types import MethodType
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from dynamics_common import require, base_hash, hash_summary, tensor_hash


def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def drain(dit):
    import torch
    off=getattr(dit,'offloader',None)
    if off:
        for i in list(off.futures):off._wait_blocks_move(i)
    torch.cuda.synchronize()


def relative(x,y):
    import torch
    x=x.float();y=y.float();require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()),'Nonfinite prediction')
    return float((x-y).norm()/x.norm().clamp_min(1e-12))


def fixture(cfg,device):
    import torch
    from safetensors.torch import load_file
    from fizgig.dataset.masks import load_mask
    root=Path(cfg).parent;w=h=704
    x=load_file(str(root/'cache/fixture00_0704x0704_mossimage.safetensors'))['latent_44x44'][None]
    cond=load_file(str(root/'cache/fixture00_mossimage_te.safetensors'))['cond__hidden_states']
    noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(7221))
    mask=load_mask(str(root/'images/fixture00-masklabel.png'),(w,h),(w,h),(44,44));require(mask is not None,'Missing latent mask')
    return x.to(device),noise.to(device),{'hidden_states':cond.to(device)},torch.from_numpy(mask).to(device)


def regional(x,weights):
    return float((x.square().mean(dim=1)*weights).sum()/weights.sum().clamp_min(1e-12))


def prediction_probe(driver,dit,net,cfg,*,strengths=(0.,1.,0.),store=None):
    import torch
    x,n,cond,mask=fixture(cfg,'cuda');target=n-x
    dit.eval();driver.block_swap_mode(dit,inference=True)
    output={};tensors={}
    try:
        with torch.no_grad():
            for t in (.2,.7):
                state={'xt':(1-t)*x+t*n,'t':t};base=None
                for i,s in enumerate(strengths):
                    net.set_trainable_multiplier(s);p=driver.predict(dit,state,cond).float();drain(dit)
                    require(torch.isfinite(p).all(),'Nonfinite full-model prediction')
                    if base is None:base=p.clone()
                    k=f't{t}_{i}_s{s}';tensors[k]=p.cpu().contiguous()
                    output[k]={'relative_to_base':relative(base,p),'subject_mse':regional(p-target,mask),'background_mse':regional(p-target,1-mask),
                               'subject_drift_mse':regional(p-base,mask),'background_drift_mse':regional(p-base,1-mask)}
        for t in (.2,.7):
            if strengths==(0.,1.,0.):
                require(output[f't{t}_2_s0.0']['relative_to_base']<=.005,'Strength-zero/repeat drift exceeds 0.5%')
        if store:
            from safetensors.torch import save_file
            save_file(tensors,str(store))
        return {'latent_mask_mean':float(mask.mean()),'inputs':{'latent':tensor_hash(x),'noise':tensor_hash(n),'cond':tensor_hash(cond['hidden_states']),'mask':tensor_hash(mask)},'predictions':output}
    finally:
        net.set_trainable_multiplier(1.)
        drain(dit)


def layer_metrics(net,lora_path=None):
    """Sample 16 evenly spaced rows of every target and 8 fixed activation vectors.
    Relative changes against the same dequantized weights, excluding bias and quantization rounding.
    No full dense effective weights or extra model copies.
    """
    import torch
    from safetensors.torch import load_file
    lora=load_file(str(lora_path)) if lora_path else None
    result={}
    with torch.no_grad():
        for name,rot in net.oftv2_adapters().items():
            full=name.removeprefix('diffusion_model.');base=net.wrapped[full].base
            ix=torch.linspace(0,base.out_features-1,min(16,base.out_features)).long().to(base.weight.device)
            w=base.weight.detach().index_select(0,ix).cpu().float()
            if base.weight.dtype==torch.int8:
                sc=base._int8_wscale.detach().reshape(-1).cpu().index_select(0,ix.cpu());w*=sc[:,None]
            r=rot.rotation().detach().cpu();d=torch.einsum('onk,nkc->onc',w.reshape(-1,rot.num_blocks,rot.block_size),r.mT).reshape_as(w)-w
            x=torch.randn((8,w.shape[1]),generator=torch.Generator().manual_seed(918))
            y=x@w.T
            row={'oft_weight_relative':relative(w,w+d),'oft_output_relative':relative(y,y+x@d.T),'sampled_rows':w.shape[0]}
            if lora is not None:
                stem='lora_unet_'+full.replace('.','_');a=lora[stem+'.lora_down.weight'].float();b=lora[stem+'.lora_up.weight'].float().index_select(0,ix.cpu());delta=b@a*(float(lora[stem+'.alpha'])/a.shape[0])
                row.update(lora_weight_relative=relative(w,w+delta),lora_output_relative=relative(y,y+x@delta.T))
            result[name]=row
    return result


def native(j,out):
    import torch
    from fizgig.families.moss_image import MOSS_IMAGE
    from fizgig.families import quant
    from fizgig.families.lora import FamilyLoRA
    from fizgig.oftv2.stream_probe import stream_dit,load_bf16
    from fizgig.oftv2.r4b import checkpoint_provenance
    from fizgig.modules import int8_train
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
    if j['compute']=='fp32':torch.backends.cuda.matmul.allow_tf32=False
    provenance=checkpoint_provenance(j['base']);driver=MOSS_IMAGE.load_driver();driver.set_options({})
    driver.stream_dit=MethodType(stream_dit,driver);driver.load_dit=MethodType(load_bf16,driver);driver.force_stream_load=True
    driver.int8_weight_only=j['activation']=='bf16';device=torch.device('cuda')
    dit,swapped=quant.load_base(driver,j['base'],device,j['precision'],j['swap'],supports_backward=False)
    net=FamilyLoRA(dit,driver,device=device);net.add_trainable(16,16,kind='oftv2',oftv2_block_size=16,oftv2_compute=j['compute']);net.load_trainable(j['adapter']);drain(dit)
    frozen=base_hash(dit);result={'source':provenance,'mode':j['mode'],'runtime_weight_dtype':str(next(iter(net.wrapped.values())).base.weight.dtype),'layers':layer_metrics(net,j.get('lora'))}
    result.update(prediction_probe(driver,dit,net,j['cfg'],store=out/'predictions.safetensors'))
    # Same cached condition and native sampler for within-Fizgig visual comparisons.
    _,_,cond,_=fixture(j['cfg'],'cuda');latents={}
    for label,s in [('base',0.),('oft',1.)]:
        net.set_trainable_multiplier(s)
        with torch.no_grad():
            z=driver.generate(dit,cond,704,704,steps=16,seed=42,cfg=1.,options={'sampler':'euler','schedule':'simple','uncond_skip':()})
        drain(dit);require(torch.isfinite(z).all(),'Nonfinite generated latents');latents[label]=z.detach().cpu().float().contiguous()
    from safetensors.torch import save_file
    save_file(latents,str(out/'latents.safetensors'));result['base_after']=hash_summary(base_hash(dit),frozen);require(result['base_after']['match'],'Base mutation')
    result['fallbacks']=int8_train._FALLBACK_COUNT;require(result['fallbacks']==0,'Unexpected INT8 activation fallback')
    result['peak_reserved_gib']=torch.cuda.max_memory_reserved()/2**30
    result['status']='PASS';write(out/'result.json',result)


def decode(j,out):
    import torch
    from safetensors.torch import load_file
    from fizgig.families.moss_image import MOSS_IMAGE
    driver=MOSS_IMAGE.load_driver();vae=driver.load_vae(j['vae'],'cuda')
    with torch.no_grad():
        for name,z in load_file(j['latents']).items():
            im=driver.decode(vae,z.cuda(),704,704);require(im.size==(704,704),'Unexpected image shape');im.save(out/(name+'.png'))
    write(out/'result.json',{'status':'PASS'})


def train(j,out,args):
    import torch
    from dynamics_probe import install_observation
    from r1_probe import state_fingerprints
    from fizgig.families import train as trainer
    from fizgig.families.lora import FamilyLoRA
    from fizgig.moss_image.driver import MOSSImageDriver
    from fizgig.training import optimizers,ema as ema_module
    from fizgig.modules import int8_train
    from fizgig.oftv2.serialization import adapter_tensors
    from safetensors.torch import load_file,save_file
    net_ref=[None];report={'inputs':[],'mask_calls':0,'prior_calls':0,'restored_raw':False,'restored_optimizer':False,'losses':[]}
    orig_add=FamilyLoRA.add_trainable
    def add(self,*a,**kw):
        ret=orig_add(self,*a,**kw)
        if self.kind=='oftv2':
            net_ref[0]=self;report['projections']=len(self.oftv2_adapters());report['unique_rotations']=len(self.unique_oftv2_adapters());report['params']=sum(p.numel() for p in self.parameters());report['runtime_forward']=sorted({getattr(w.base.forward,'__name__','unknown') for w in self.wrapped.values()});report['options']=self.oftv2_options
        return ret
    FamilyLoRA.add_trainable=add
    old_load=FamilyLoRA.load_trainable
    def restore(self,path,*a,**kw):
        ret=old_load(self,path,*a,**kw)
        if self.kind=='oftv2':
            saved=load_file(str(path));actual=adapter_tensors(self.oftv2_adapters());require(saved.keys()==actual.keys() and all(torch.equal(saved[k],actual[k]) for k in saved),'Restored adapter mismatch')
            if Path(path).name=='lora.safetensors':report['restored_raw']=True
        return ret
    FamilyLoRA.load_trainable=restore
    old_ema=ema_module.EMAWeights
    class ObservedEMA(old_ema):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);require(self.on_cpu,'EMA not on CPU');report['ema_cpu']=True
        def load_state_dict(self,sd):
            super().load_state_dict(sd);actual=self.state_dict();require(actual['n']==sd['n'] and actual['decay']==sd['decay'] and all(torch.equal(x,y) for x,y in zip(actual['shadow'],sd['shadow'])),'EMA restore mismatch');report['restored_ema']=True
    ema_module.EMAWeights=ObservedEMA
    old_create=optimizers.create_optimizer
    def create(*a,**kw):
        opt,label=old_create(*a,**kw);old=opt.load_state_dict
        def load(sd):
            before=state_fingerprints(sd);ret=old(sd);require(before==state_fingerprints(opt.state_dict()),'Optimizer restore mismatch');report['restored_optimizer']=True;return ret
        opt.load_state_dict=load
        # Only first-update tensors, for same-target numerical comparison. Avoid huge per-step traces.
        seen=[False]
        def pre(opt,*_):
            if not seen[0] and j.get('capture_grad'):
                grads={k:m.weight.grad.detach().cpu().contiguous() for k,m in net_ref[0].unique_oftv2_adapters().items()};require(all(torch.isfinite(v).all() for v in grads.values()),'Nonfinite gradient');save_file(grads,str(out/'first_gradient.safetensors'));seen[0]=True
        opt.register_step_pre_hook(pre);return opt,label
    optimizers.create_optimizer=create
    old_loss=MOSSImageDriver.training_loss
    def loss(self,dit,latents,cond,generator,**kw):
        mask=kw.get('loss_mask');prior=kw.get('prior');require(mask is not None and torch.isfinite(mask).all() and mask.min()<mask.max(),'Invalid/missing mask')
        report['mask_calls']+=1;report['prior_calls']+=int(prior is not None)
        if len(report['inputs'])<4:
            report['inputs'].append({'latent':tensor_hash(latents),'condition':tensor_hash(cond['hidden_states']),'rng':tensor_hash(generator.get_state()),'mask':tensor_hash(mask),'weight_mean':float(mask.mean())})
        ret=old_loss(self,dit,latents,cond,generator,**kw);report['losses'].append({'loss':float(ret[0].detach()),'t':float(ret[1]['t'])});return ret
    MOSSImageDriver.training_loss=loss
    # Observe the existing production prior callback. Do not substitute loss or optimizer.
    old_prior=trainer._MaskPrior.base
    def prior_base(self,forward):
        def checked():
            require(not torch.is_grad_enabled() and all(w.scales['lora']==0. for w in self.net.wrapped.values() if 'lora' in w.adapters),'Prior forward not disabled/no-grad');return forward()
        val=old_prior(self,checked);require(all(w.scales['lora']==1. for w in self.net.wrapped.values() if 'lora' in w.adapters),'Prior failed to restore adapter');return val
    trainer._MaskPrior.base=prior_base
    finish=install_observation(out,False,True,True)
    sys.argv=[str(ROOT/'src/fizgig/families/train.py'),*args]
    try:trainer.main()
    except SystemExit as exc:
        if exc.code not in (0,None):raise
    finish();net=net_ref[0];require(net is not None,'No network')
    expected=j['expected'];require(report['params']==expected['params'] and report['projections']==expected['projections'] and report['unique_rotations']==expected['unique_rotations'],'Target layout mismatch')
    require(report['mask_calls']==j['steps'] and report['prior_calls']==(j['steps'] if j['prior'] else 0),'Unexpected mask/prior count')
    require(report['runtime_forward']==[j['forward_name']],'Wrong INT8 runtime forward')
    trace=json.loads((out/'trace.json').read_text());require(trace['updates']==j['steps']//4 and trace['base_after']['match'],'Invalid training counters/base mutation')
    require(report.get('ema_cpu') and int8_train._FALLBACK_COUNT==0,'EMA placement or INT8 fallback failed')
    if j.get('resume'):require(report['restored_raw'] and report['restored_optimizer'] and report.get('restored_ema'),'Resume not verified')
    if j.get('evaluate'):
        driver=net.driver;dit=net.dit;report['raw_probe']=prediction_probe(driver,dit,net,j['cfg']);report['raw_layers']=layer_metrics(net)
        # Final training is complete; evaluate the actual saved EMA export on exactly the same base.
        net.load_trainable(j['export']);report['ema_probe']=prediction_probe(driver,dit,net,j['cfg']);report['ema_layers']=layer_metrics(net)
        require(hash_summary(base_hash(dit))['sha256']==trace['base']['sha256'],'Base changed during evaluation')
    report['status']='PASS';write(out/'result.json',report)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('native','decode','train'));p.add_argument('--job',type=Path,required=True);a=p.parse_args();j=json.loads(a.job.read_text(encoding='utf-8'));out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if a.phase=='native':native(j,out)
    elif a.phase=='decode':decode(j,out)
    else:train(j,out,j['trainer_args'])

if __name__=='__main__':main()
