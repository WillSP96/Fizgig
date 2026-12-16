"""Gate 4E isolated ComfyUI encoding, sampling and decoder regression; no installed-node edits."""
from __future__ import annotations
import argparse, json, sys, os, time, importlib.util, inspect, logging
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference_contract import expected, validate_export, validate_mapping, relative

def require(c,msg):
    if not c: raise RuntimeError(msg)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--phase',choices=['encode','sample','decode','regression'],required=True);a=p.parse_args()
    j=json.loads(a.job.read_text(encoding='utf-8'));out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    root=Path(j['comfy_root']);os.chdir(root);sys.path.insert(0,str(root));sys.argv=[str(root/'main.py'),'--lowvram','--disable-dynamic-vram']
    import torch
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd as sd, comfy.model_management as mm, comfy.lora as cl, comfy.weight_adapter, comfy.utils, comfy.lora_convert, comfy.model_base
    import nodes,folder_paths
    from safetensors.torch import load_file
    from safetensors import safe_open
    from PIL import Image
    require(torch.cuda.is_available(),'CUDA required')
    r={'status':'RUNNING','phase':a.phase,'cases':{}}
    def flush():
        f=out/(a.phase+'.json');tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(f)
    def finite(x): return bool(torch.isfinite(x).all())
    def cpu(x):
        if isinstance(x,torch.Tensor):require(finite(x),'Nonfinite conditioning');return x.detach().cpu().clone()
        if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
        if isinstance(x,list):return [cpu(v) for v in x]
        if isinstance(x,tuple):return tuple(cpu(v) for v in x)
        if x is None or isinstance(x,(str,int,float,bool)):return x
        raise TypeError(type(x))
    if a.phase=='encode':
        clip=sd.load_clip(ckpt_paths=[j['text_encoder']],embedding_directory=folder_paths.get_folder_paths('embeddings'),clip_type=sd.CLIPType.MOSS_IMAGE)
        enc=nodes.CLIPTextEncode();payload={'negative':cpu(enc.encode(clip,'')[0]),'positive':{}}
        for name,prompt in j['prompts'].items():
            print('Encoding '+name,flush=True);payload['positive'][name]=cpu(enc.encode(clip,prompt)[0])
        torch.save(payload,out/'conditioning.pt');torch.load(out/'conditioning.pt',weights_only=True,map_location='cpu')
    elif a.phase=='sample':
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        ext=Path(j['extension']);spec=importlib.util.spec_from_file_location('oftv2_gate_plugin',ext/'__init__.py',submodule_search_locations=[str(ext)])
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);cls=mod.OFTv2Adapter
        require(cls in comfy.weight_adapter.adapters,'Extension registration missing')
        payload=torch.load(out/'conditioning.pt',weights_only=True,map_location='cpu');base=sd.load_diffusion_model(j['convrot'],model_options={});require(base is not None and isinstance(base.model,comfy.model_base.MOSSImage),'Not native MOSSImage')
        keymap=cl.model_lora_keys_unet(base.model,{})
        orig=cls.calculate_weight;sig=inspect.signature(orig);observed=set();warnings=[]
        class Capture(logging.Handler):
            def emit(self,rec):
                msg=rec.getMessage()
                if rec.levelno>=logging.WARNING and any(k in msg.lower() for k in ('oftv2','not loaded','could not patch')):warnings.append(msg[:2000])
        handler=Capture();logging.getLogger().addHandler(handler)
        def wrap(self,*args,**kwargs):
            bound=sig.bind(self,*args,**kwargs);v=orig(self,*args,**kwargs);offset=bound.arguments.get('offset')
            if float(bound.arguments.get('strength',0))!=0:observed.add((str(bound.arguments.get('key')),tuple(offset) if offset is not None else None))
            return v
        cls.calculate_weight=wrap
        targets={(d[0],d[1]) if isinstance(d,tuple) else (d,None) for d,_ in expected().values()};latents={}
        try:
            for variant,path in [('base',None),*j['adapters'].items(),('base_repeat',None)]:
                mm.unload_all_models();mm.soft_empty_cache();model=base;observed.clear()
                if path:
                    ts=load_file(path,device='cpu')
                    with safe_open(path,framework='pt',device='cpu') as f: r['cases'][variant]={'export':validate_export(ts,f.metadata() or {})}
                    patches=cl.load_lora(comfy.lora_convert.convert_lora(dict(ts)),keymap);r['cases'][variant]['mapping']=validate_mapping(keymap,patches,cls);del patches
                    model,_=sd.load_lora_for_models(base,None,dict(ts),1.,0.);require(sum(len(v) for v in model.patches.values())==252,'Missing registered patches');del ts
                model=ModelSamplingSD3().patch(model,5)[0];slg=SkipLayerGuidanceDiTSimple();fn=getattr(slg,'execute',None) or slg.skip_guidance
                rr=fn(model,start_percent=0.,end_percent=1.,double_layers='',single_layers='22');model=rr[0] if isinstance(rr,(tuple,list)) else rr.result[0]
                for prompt in (['train'] if variant=='base_repeat' else j['prompts']):
                    for seed in ([j['seeds'][0]] if variant=='base_repeat' else j['seeds']):
                        key=f'{variant}__{prompt}__{seed}';start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        latent={'samples':torch.zeros((1,128,j['size']//16,j['size']//16),dtype=torch.float32)}
                        x=nodes.common_ksampler(model,seed,j['steps'],3.,'euler','sgm_uniform',cpu(payload['positive'][prompt]),cpu(payload['negative']),latent,denoise=1.)[0]['samples'].detach().cpu().float().clone()
                        require(finite(x),key+' nonfinite');latents[key]=x;r['cases'][key]={'seconds':time.monotonic()-start,'reserved_gib':torch.cuda.max_memory_reserved()/2**30};flush();print(key,flush=True)
                if path:require(targets<=observed,variant+' missing runtime patch pairs');r['cases'][variant]['runtime_pairs']=len(observed)
                del model
            drift=relative(latents[f'base__train__{j["seeds"][0]}'],latents[f'base_repeat__train__{j["seeds"][0]}']);require(drift<=.01,'Repeated base drift exceeds 1%');r['baseline_repeat_relative']=drift
            for variant in j['adapters']:
                effects={f'{prompt}__{seed}':relative(latents[f'base__{prompt}__{seed}'],latents[f'{variant}__{prompt}__{seed}']) for prompt in j['prompts'] for seed in j['seeds']};r['cases'][variant]['effects']=effects;require(max(effects.values())>max(1e-7,3*drift),'No measurable adapter effect '+variant)
            require(not warnings,'Patch warning: '+str(warnings));torch.save(latents,out/'latents.pt')
        finally:cls.calculate_weight=orig;logging.getLogger().removeHandler(handler)
    else:
        state,md=comfy.utils.load_torch_file(j['vae'],return_metadata=True);vae=sd.VAE(sd=state,metadata=md);del state
        def decode(x):
            arg=x.clone();before=arg.clone();img=nodes.VAEDecode().decode(vae,{'samples':arg})[0].detach().cpu().float().clone()
            require(finite(img) and tuple(img.shape)==(1,x.shape[-2]*16,x.shape[-1]*16,3),'Invalid decoded image');require(float(img.std())>.005,'Near-constant decoded image')
            return img,not torch.equal(arg,before)
        def pixels(img):return (img[0].clamp(0,1)*255).round().byte()
        def save(name,img):Image.fromarray(pixels(img).numpy()).save(out/(name+'.png'))
        def diff(a,b):
            d=(a.float()-b.float()).abs();pd=(pixels(a).float()-pixels(b).float()).abs();return {'float_mae':float(d.mean()),'pixel_mae':float(pd.mean()),'pixel_max':float(pd.max()),'exact':bool(torch.equal(a,b))}
        if a.phase=='regression':
            lat=torch.load(j['prior_latents'],weights_only=True,map_location='cpu');x=lat['base'];r['saved_latent_comparison']={k:relative(x,lat[k]) for k in ('base_repeat','zero')};flush();require(torch.equal(x,lat['base_repeat']) and torch.equal(x,lat['zero']),'Prior saved baseline latents differ; comparison before save was not sufficient')
            first,mut=decode(x);second,m2=decode(x);other,m3=decode(lat['ema_1']);last,m4=decode(lat['base_repeat']);zero,m5=decode(lat['zero'])
            for name,im in [('first',first),('second',second),('other',other),('last',last),('zero',zero)]:save(name,im)
            r['mutation']=[mut,m2,m3,m4,m5];r['comparisons']={k:diff(first,v) for k,v in [('immediate',second),('interleaved',last),('zero',zero)]};r['stable']=all(v['pixel_mae']<=.25 and v['pixel_max']<=3 for v in r['comparisons'].values());flush()
        else:
            lat=torch.load(out/'latents.pt',weights_only=True,map_location='cpu');first=None;baseline_key=f'base__train__{j["seeds"][0]}'
            for name,x in lat.items():
                im,mut=decode(x);save(name,im);r['cases'][name]={'input_mutated':mut,'pixel_std':float(im.std())};flush()
                if name==baseline_key:first=im
                if name==f'base_repeat__train__{j["seeds"][0]}':r['repeat']=diff(first,im)
            same,mut=decode(lat[baseline_key]);r['identical_input_repeat']=diff(first,same);r['identical_input_mutated']=mut;save('identical_input_repeat',same);flush()
            require(r['identical_input_repeat']['pixel_mae']<=.25 and r['identical_input_repeat']['pixel_max']<=3,'Identical-input decoder drift exceeds threshold; image comparisons invalid')
            if torch.equal(lat[baseline_key],lat[f'base_repeat__train__{j["seeds"][0]}']):require(r['repeat']['pixel_mae']<=.25 and r['repeat']['pixel_max']<=3,'Equal-latent baseline decode mismatch')
    r['status']='PASS';flush();print('PASS_'+a.phase.upper(),flush=True)
if __name__=='__main__':main()
