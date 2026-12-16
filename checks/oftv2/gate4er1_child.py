"""One saved latent per isolated ComfyUI decoder process."""
import argparse, json, os, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);p.add_argument('--key',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--backend',choices=['gpu','cpu'],required=True);a=p.parse_args()
    j=json.loads(a.job.read_text(encoding='utf-8'));root=Path(j['comfy_root']);os.chdir(root);sys.path.insert(0,str(root))
    sys.argv=[str(root/'main.py'),'--disable-dynamic-vram']+(['--cpu','--cpu-vae'] if a.backend=='cpu' else ['--lowvram'])
    import torch
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd as sd, comfy.utils, comfy.model_management as mm
    import nodes
    from PIL import Image
    if a.backend=='gpu' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    x=torch.load(j['latents'],weights_only=True,map_location='cpu')[a.key]
    if tuple(x.shape)!=(1,128,32,32) or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise RuntimeError('Invalid saved latent')
    before=x.clone();arg=x.clone()
    state,md=comfy.utils.load_torch_file(j['vae'],return_metadata=True);vae=sd.VAE(sd=state,metadata=md);del state
    if torch.device(vae.device).type!=('cuda' if a.backend=='gpu' else 'cpu'):raise RuntimeError('Unexpected VAE device: '+str(vae.device))
    if a.backend=='gpu':torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():im=nodes.VAEDecode().decode(vae,{'samples':arg})[0].detach().cpu().float().clone()
    if tuple(im.shape)!=(1,512,512,3) or not torch.isfinite(im).all() or float(im.std())<=.005 or not torch.equal(arg,before):raise RuntimeError('Invalid image or mutated latent')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray((im[0].clamp(0,1)*255).round().byte().numpy()).save(a.out.with_suffix('.png'))
    r={'status':'PASS','key':a.key,'backend':a.backend,'vae_device':str(vae.device),'vae_dtype':str(getattr(vae,'vae_dtype',None)),'pixel_std':float(im.std()),'input_mutated':False}
    if a.backend=='gpu':
        torch.cuda.synchronize();r.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30);del vae;mm.unload_all_models();mm.soft_empty_cache();r['post_cleanup_allocated_gib']=torch.cuda.memory_allocated()/2**30
    a.out.with_suffix('.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print('PASS_DECODE',a.key,flush=True)
if __name__=='__main__':main()
