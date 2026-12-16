"""Run actual installed ComfyUI nodes/patcher in a private low-VRAM process, no server or custom-node writes."""
from __future__ import annotations
import argparse, gc, importlib.util, inspect, json, logging, os, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from inference_contract import expected,validate_export,validate_mapping,assess_latents

def require(c,m):
    if not c: raise RuntimeError(m)

def revision(p):
    try: return subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.SubprocessError): return 'unknown'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('comfy-root','extension','base','vae','text-encoder','raw','ema','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--size',type=int,default=512);p.add_argument('--steps',type=int,default=24);p.add_argument('--seed',type=int,default=42);p.add_argument('--prompt',default='An orange circle and a green rectangle on a blue background, clean geometric illustration')
    p.add_argument('--phase', choices=('encode','sample','decode'), required=True);p.add_argument('--conditioning',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);r={'status':'RUNNING','base':str(a.base),'cases':{},'warnings':[]}
    if a.phase=='decode': r=json.loads((a.out/'result.json').read_text(encoding='utf-8'))
    def flush():
        target=a.out/('encode.json' if a.phase=='encode' else 'result.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(target)
    flush()
    class Capture(logging.Handler):
        def emit(self,record):
            msg=record.getMessage()
            if record.levelno>=logging.WARNING and ('oftv2' in msg.lower() or 'not loaded' in msg.lower() or 'could not patch' in msg.lower()):r['warnings'].append(msg[:2000])
    handler=Capture();logging.getLogger().addHandler(handler)
    try:
        os.chdir(a.comfy_root);sys.path.insert(0,str(a.comfy_root));sys.argv=[str(a.comfy_root/'main.py'),'--lowvram','--disable-dynamic-vram']
        import torch
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.sd as sd, comfy.lora as cl, comfy.weight_adapter, comfy.model_management as mm, comfy.model_base
        import comfy.utils, comfy.lora_convert
        import nodes, folder_paths
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        from safetensors.torch import load_file
        from safetensors import safe_open
        from PIL import Image
        require(torch.cuda.is_available(),'CUDA required');require(a.size%32==0 and 256<=a.size<=1024 and 4<=a.steps<=50,'Size/steps outside bounded gate')
        if a.phase=='encode':
            print('Encoding prompts in isolated process',flush=True)
            clip=sd.load_clip(ckpt_paths=[str(a.text_encoder)],embedding_directory=folder_paths.get_folder_paths('embeddings'),clip_type=sd.CLIPType.MOSS_IMAGE)
            positive=nodes.CLIPTextEncode().encode(clip,a.prompt)[0];negative=nodes.CLIPTextEncode().encode(clip,'')[0]
            def cpu(x):
                if isinstance(x,torch.Tensor):
                    require(bool(torch.isfinite(x).all()),'Nonfinite conditioning');return x.detach().cpu()
                if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
                if isinstance(x,list):return [cpu(v) for v in x]
                if isinstance(x,tuple):return tuple(cpu(v) for v in x)
                if x is None or isinstance(x,(str,int,float,bool)):return x
                raise TypeError(f'Unsupported conditioning object: {type(x)}')
            payload=cpu({'positive':positive,'negative':negative})
            tmp=a.conditioning.with_suffix('.tmp');torch.save(payload,tmp);torch.load(tmp,map_location='cpu',weights_only=True);tmp.replace(a.conditioning)
            r['status']='PASS_ENCODE';flush();return 0
        if a.phase=='sample':
            with safe_open(str(a.base),framework='pt',device='cpu') as f:
                r['checkpoint_header']={'tensor_count':len(f.keys()),'metadata':f.metadata() or {},'first_weight_dtype':next((f.get_slice(k).get_dtype() for k in f.keys() if k.endswith('.weight')),'unknown')}
            r.update(torch=str(torch.__version__),device=torch.cuda.get_device_name(),comfy_commit=revision(a.comfy_root),extension_commit=revision(a.extension),vram_state=str(mm.vram_state),settings={'size':a.size,'steps':a.steps,'seed':a.seed,'prompt':a.prompt,'cfg':3,'sampler':'euler','scheduler':'sgm_uniform','shift':5,'slg':'22,0-1'})
            spec=importlib.util.spec_from_file_location('oftv2_gate_plugin',a.extension/'__init__.py',submodule_search_locations=[str(a.extension)])
            mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);cls=mod.OFTv2Adapter
            require(cls in comfy.weight_adapter.adapters,'Extension did not register OFTv2')
            exports={};metadata={}
            for name,path in [('raw',a.raw),('ema',a.ema)]:
                tensors=load_file(str(path),device='cpu')
                with safe_open(str(path),framework='pt',device='cpu') as f: metadata[name]=f.metadata() or {}
                r[name+'_export']=validate_export(tensors,metadata[name]);exports[name]=tensors
            require(r['raw_export']['block_size']==r['ema_export']['block_size'],'Raw and EMA block size differs')
            payload=torch.load(a.conditioning,map_location='cpu',weights_only=True)
            positive,negative=payload['positive'],payload['negative']
            print('Loading actual diffusion checkpoint',flush=True)
            base=sd.load_diffusion_model(str(a.base),model_options={});require(base is not None and isinstance(base.model,comfy.model_base.MOSSImage),'Checkpoint did not load as native MOSSImage')
            keymap=cl.model_lora_keys_unet(base.model,{})
            for name,tensors in exports.items():
                patches=cl.load_lora(comfy.lora_convert.convert_lora(dict(tensors)),keymap)
                r[name+'_mapping']=validate_mapping(keymap,patches,cls);del patches
            flush();print('All 252 mappings validated for both exports',flush=True)
            # Wrap the actual extension only for process-local observation. Do not change its result.
            original=cls.calculate_weight;sig=inspect.signature(original);calls={};active=''
            def observed(self,*args,**kwargs):
                bound=sig.bind(self,*args,**kwargs);key=str(bound.arguments.get('key'));offset=bound.arguments.get('offset')
                strength=float(bound.arguments.get('strength',0));out=original(self,*args,**kwargs)
                if strength!=0:
                    rec=calls.setdefault(active,{'count':0,'keys':set(),'slices':set()});rec['count']+=1;rec['keys'].add(key);rec['slices'].add((key,tuple(offset) if offset is not None else None))
                return out
            cls.calculate_weight=observed
            cases=[('base',None,0),('zero','ema',0),('ema_05','ema',.5),('ema_1','ema',1),('ema_15','ema',1.5),('raw_1','raw',1),('base_repeat',None,0)]
            latents={}
            for name,kind,strength in cases:
                active=name;start=time.monotonic();torch.cuda.reset_peak_memory_stats()
                # Reload the base's unpatched state between variants, not a composition of previous patches.
                mm.unload_all_models();mm.soft_empty_cache()
                model=base
                if kind and strength!=0:
                    model,_=sd.load_lora_for_models(base,None,dict(exports[kind]),strength,0)
                    require(sum(len(v) for v in model.patches.values())==252,'Native patcher did not register exactly 252 entries')
                elif kind:
                    # Standard LoraLoader short-circuits at zero strength, as does this path.
                    model=base
                model=ModelSamplingSD3().patch(model,5)[0]
                slg=SkipLayerGuidanceDiTSimple();fn=getattr(slg,'execute',None) or slg.skip_guidance
                result=fn(model,start_percent=0.,end_percent=1.,double_layers='',single_layers='22')
                model=result[0] if isinstance(result,(tuple,list)) else result.result[0]
                latent={'samples':torch.zeros((1,128,a.size//16,a.size//16),dtype=torch.float32)}
                sampled=nodes.common_ksampler(model,a.seed,a.steps,3.,'euler','sgm_uniform',positive,negative,latent,denoise=1.)[0]['samples'].detach().cpu().float()
                require(bool(torch.isfinite(sampled).all()),name+' nonfinite latent');latents[name]=sampled
                entry={'strength':strength,'seconds':time.monotonic()-start,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'latent_std':float(sampled.std())}
                if strength:
                    q=calls.get(name,{'count':0,'keys':set(),'slices':set()});entry.update(patch_calls=q['count'],unique_weight_keys=len(q['keys']),observed_key_offset_pairs=len(q['slices']))
                    physical={dest[0] if isinstance(dest,tuple) else dest for dest,_ in expected().values()}
                    missing=physical-q['keys'];entry['missing_weight_keys']=sorted(missing)
                    expected_pairs={(dest[0],dest[1]) if isinstance(dest,tuple) else (dest,None) for dest,_ in expected().values()}
                    missing_pairs=expected_pairs-q['slices'];entry['missing_patch_pairs']=[str(x) for x in sorted(missing_pairs,key=str)]
                    r['cases'][name]=entry;flush()
                    require(q['count']>=252 and not missing and not missing_pairs,name+' did not exercise every required weight/slice')
                r['cases'][name]=entry;flush();print(name,entry,flush=True);del model
            cls.calculate_weight=original
            r['latent_comparison']=assess_latents(latents);flush()
            c=r['latent_comparison'];require(c['baseline_stable'] and c['zero_equivalent'],'Unstable repeated base or strength-zero mismatch')
            require(c['nonzero_effect_above_repeat'],'No measurable nonzero adapter effect above baseline repeat drift')
            require(not r['warnings'],'OFTv2/patch warnings were emitted; inspect report')
            torch.save(latents,a.out/'latents.pt');r['status']='PASS_SAMPLE';flush();return 0
        require(r['status']=='PASS_SAMPLE','Sampling did not pass')
        latents=torch.load(a.out/'latents.pt',map_location='cpu',weights_only=True)
        # Load the real VAE only after diffusion sampling, preserving RAM headroom.
        state,md=comfy.utils.load_torch_file(str(a.vae),return_metadata=True);vae=sd.VAE(sd=state,metadata=md);del state
        for name,x in latents.items():
            img=nodes.VAEDecode().decode(vae,{'samples':x})[0].detach().cpu().float()
            require(bool(torch.isfinite(img).all()),name+' nonfinite decoded image')
            require(tuple(img.shape)==(1,a.size,a.size,3),f'{name} unexpected image shape {tuple(img.shape)}')
            pixels=(img[0].clamp(0,1)*255).round().byte().numpy();Image.fromarray(pixels).save(a.out/(name+'.png'))
            r['cases'][name]['pixel_std']=float(img.std());r['cases'][name]['pixel_range']=[float(img.min()),float(img.max())];flush()
            require(float(img.std())>.005,name+' near-constant decoded image')
        c=r['latent_comparison'];require(c['baseline_stable'] and c['zero_equivalent'],'Unstable repeated base or strength-zero mismatch')
        require(c['nonzero_effect_above_repeat'],'No measurable nonzero adapter effect above baseline repeat drift')
        require(not r['warnings'],'OFTv2/patch warnings were emitted; inspect report')
        r['status']='PASS_INFERENCE_PATH'
    except BaseException:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    finally: logging.getLogger().removeHandler(handler);flush()
    print(r['status'],flush=True);return 0 if r['status']=='PASS_INFERENCE_PATH' else 1
if __name__=='__main__':raise SystemExit(main())
