"""Gate 4D full-size export and split-QKV mapping contract; independent of Comfy imports."""
from __future__ import annotations
import math

SUFFIX='.oft_R.weight'
TARGETS=('q','k','v','o','ffn_up_gate','ffn_down')

def expected():
    result={}
    for layer in range(42):
        prefix=f'diffusion_model.layers.{layer}.proj.'
        for i,t in enumerate(TARGETS):
            stem=prefix+t
            dest=(prefix+'qkv.weight',(0,i*3072,3072)) if i<3 else stem+'.weight'
            result[stem+SUFFIX]=(dest,8192 if t=='ffn_down' else 3072)
    return result

def validate_export(tensors,metadata):
    import torch
    e=expected()
    if set(tensors)!=set(e): raise ValueError(f'Export key mismatch: missing={sorted(set(e)-set(tensors))}, extra={sorted(set(tensors)-set(e))}')
    if (metadata.get('network_type'),metadata.get('rotation'),metadata.get('oftv2_format'))!=('oftv2','unscaled_neumann5','1'): raise ValueError('Unsupported OFTv2 metadata')
    b=int(metadata['oftv2_block_size'])
    if b not in (8,16,32,64): raise ValueError('Unsupported block size')
    nonzero=0
    for key,(_,d) in e.items():
        x=tensors[key]
        if x.dtype!=torch.float32 or tuple(x.shape)!=(d//b,b*(b-1)//2) or not bool(torch.isfinite(x).all()): raise ValueError(f'Invalid tensor: {key}')
        nonzero+=int(bool(torch.count_nonzero(x)))
    if not nonzero: raise ValueError('Export is entirely zero')
    return {'block_size':b,'tensors':len(e),'nonzero_tensors':nonzero}

def validate_mapping(keymap,patches,adapter_cls):
    e=expected(); targets={dest for dest,d in e.values()}
    for key,(dest,_) in e.items():
        if keymap.get(key[:-len(SUFFIX)])!=dest: raise ValueError(f'Incorrect projection mapping: {key}: {keymap.get(key[:-len(SUFFIX)])!r}')
    if set(patches)!=targets or any(not isinstance(v,adapter_cls) for v in patches.values()): raise ValueError('Missing, extra, or non-OFTv2 patches')
    if set().union(*(v.loaded_keys for v in patches.values()))!=set(e): raise ValueError('Not all export tensors were consumed')
    return {'adapter_patches':len(targets),'physical_weights':len({k[0] if isinstance(k,tuple) else k for k in targets}),'qkv_slices':126}

def relative(a,b):
    return float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-12))

def assess_latents(latents):
    drift=relative(latents['base'],latents['base_repeat']);zero=relative(latents['base'],latents['zero']);limit=max(.001,3*drift)
    effects={k:relative(latents['base'],latents[k]) for k in ('ema_05','ema_1','ema_15','raw_1')}
    raw_ema=relative(latents['ema_1'],latents['raw_1'])
    return {'repeat_relative':drift,'strength_zero_relative':zero,'zero_limit':limit,'baseline_stable':drift<=.01,'zero_equivalent':zero<=limit,'effects':effects,'raw_vs_ema_relative':raw_ema,'nonzero_effect_above_repeat':max(effects.values())>max(1e-7,3*drift)}
