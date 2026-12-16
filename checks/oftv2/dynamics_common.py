"""Qualification helpers; intentionally not imported by production training."""
from __future__ import annotations
import hashlib
import math
import json
from pathlib import Path
import torch


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def tensor_hash(t):
    t=t.detach().cpu().contiguous()
    h=hashlib.sha256()
    h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
    h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def base_hash(dit):
    """Hash every frozen parameter and INT8 scale by logical name, not storage address.
    Caller must finish all swap futures before calling. Never copy the entire model at once.
    """
    result={}
    for name,t in dit.named_parameters():
        if '.adapters.' in name:
            continue
        require(not t.requires_grad and not t.is_meta, f'Unexpected trainable/meta base tensor: {name}')
        key=name.replace('.base.','.')
        require(key not in result, f'Duplicate base tensor {key}')
        result[key]=tensor_hash(t)
    for name,t in dit.named_buffers():
        if name.endswith('._int8_wscale'):
            key=name.replace('.base.','.')
            require(key not in result,f'Duplicate scale {key}')
            result[key]=tensor_hash(t)
    require(result,'Empty base tensor inventory')
    return result


def hash_summary(a,b=None):
    d={'count':len(a),'sha256':hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()}
    if b is not None:
        keys=set(a)|set(b); diffs=sorted(k for k in keys if a.get(k)!=b.get(k))
        d.update(match=not diffs,mismatch_count=len(diffs),mismatch_examples=diffs[:12])
    return d


def compare_tensors(a,b):
    require(set(a)==set(b) and len(a)>0,'Different or empty tensor layouts')
    dot=aa=bb=dd=0.;max_abs=0.; worst=[]
    for k,x in a.items():
        y=b[k]; require(x.shape==y.shape and x.dtype==y.dtype,'Different tensor shape/dtype: '+k)
        x=x.double();y=y.double()
        require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()),'Nonfinite tensor: '+k)
        na=x.square().sum().item();nb=y.square().sum().item();nd=(x-y).square().sum().item();dp=(x*y).sum().item()
        aa+=na;bb+=nb;dd+=nd;dot+=dp;max_abs=max(max_abs,(x-y).abs().max().item());
        worst.append((math.sqrt(nd/max(na,1e-60)),k,math.sqrt(na),math.sqrt(nb)))
    cos=max(-1.,min(1.,dot/math.sqrt(aa*bb))) if aa>0 and bb>0 else (1. if aa==bb==0 else 0.)
    return dict(cosine=cos,relative_l2=math.sqrt(dd/max(aa,1e-60)),norm_a=math.sqrt(aa),norm_b=math.sqrt(bb),max_abs=max_abs,
                exact=dd==0,worst_layers=[dict(key=k,relative_l2=e,norm_a=na,norm_b=nb) for e,k,na,nb in sorted(worst,reverse=True)[:5]])


def compare_files(a,b):
    from safetensors.torch import load_file
    return compare_tensors(load_file(str(a)),load_file(str(b)))


def close(metrics, cosine=.98, relative=.20):
    return metrics['norm_a']>0 and metrics['norm_b']>0 and metrics['cosine']>=cosine and metrics['relative_l2']<=relative


def rotation_stats(weights,b):
    from fizgig.oftv2.rotation import OFTv2Rotation
    values={k:[] for k in ('generator_frobenius','rotation_displacement','orthogonality_error','exact_cayley_error')}
    for key,t in weights.items():
        require(t.ndim==2 and t.shape[1]==b*(b-1)//2 and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'Invalid rotation '+key)
        with torch.no_grad():
            m=OFTv2Rotation(t.shape[0]*b,b);m.weight.copy_(t)
            q=m.skew();r=m.rotation();eye=torch.eye(b)
            # Exact solve is CPU qualification only; chunk independent blocks for bounded memory.
            ix=torch.linspace(0,q.shape[0]-1,min(8,q.shape[0])).long().tolist()
            ix=sorted(set(ix+[int(q.norm(dim=(-2,-1)).argmax())]));qq=q[ix]
            exact=torch.linalg.solve(eye-qq,eye+qq)
            for k,v in zip(values,(q,(r-eye),(r.mT@r-eye),(r[ix]-exact))):values[k].append(v.norm(dim=(-2,-1)))
    result={}
    for k,vs in values.items():
        t=torch.cat(vs);require(bool(torch.isfinite(t).all()),'Nonfinite rotation diagnostic')
        result[k]=dict(median=t.median().item(),p95=torch.quantile(t,.95).item(),max=t.max().item(),count=t.numel())
    return result


def validate_extra_state(sd, optimizer, expected_updates):
    """Strict qualification-only state validation for native BatchedMuon and fixed-rate Adafactor.
    Muon has no per-tensor step field; scheduler + trainer epoch counts supply the update count.
    """
    kind=optimizer.__class__.__name__
    if kind not in ('BatchedMuon','Adafactor'):
        from fizgig.oftv2.trainer import validate_optimizer_state
        return validate_optimizer_state(sd,optimizer,expected_updates)
    require(isinstance(sd,dict) and isinstance(sd.get('state'),dict) and isinstance(sd.get('param_groups'),list),'Invalid optimizer container')
    states=sd['state'];groups=sd['param_groups'];ids=[]
    require(len(groups)==len(optimizer.param_groups),'Optimizer group count')
    for saved,current in zip(groups,optimizer.param_groups):
        require(len(saved['params'])==len(current['params']),'Optimizer parameter count')
        # Constant scheduler: hyperparameters must match the fresh optimizer except initial_lr.
        for k,v in current.items():
            if k not in ('params','initial_lr'):
                require(k in saved and saved[k]==v,'Optimizer hyperparameter changed: '+k)
        for ident,p in zip(saved['params'],current['params']):
            ids.append(ident);e=states.get(ident);require(isinstance(e,dict),'Missing optimizer state')
            require(p.ndim==2 and p.dtype==torch.float32,'Unexpected packed parameter layout')
            shapes={'momentum_buffer':tuple(p.shape)} if kind=='BatchedMuon' else {'exp_avg_sq_row':(p.shape[0],),'exp_avg_sq_col':(p.shape[1],),'RMS':()}
            if kind=='Adafactor':
                require(saved.get('relative_step') is False and saved.get('scale_parameter') is False and saved.get('beta1') is None,'Not fixed-rate unfactored-first-moment Adafactor')
                require(int(e.get('step',-1))==expected_updates,'Adafactor update count differs')
                require(set(e)==set(shapes)|{'step'},'Unexpected Adafactor state keys')
            else:require(set(e)==set(shapes),'Unexpected Muon state keys')
            for k,shape in shapes.items():
                t=e.get(k);require(torch.is_tensor(t) and tuple(t.shape)==shape and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'Invalid optimizer tensor: '+k)
                if k.startswith('exp_avg_sq') or k=='RMS':require(bool((t>=0).all()),'Negative second moment/RMS')
    require(len(set(ids))==len(ids) and set(ids)==set(states),'Wrong optimizer state identities')


def read_trace(out):
    p=Path(out)/'trace.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def file_bf16_hash(path):
    """Independent plain-file oracle: read one raw tensor at a time; no full-file mmap.
    Only float tensors, same BF16 conversion as the regular MOSS loader.
    """
    import struct
    import numpy as np
    from fizgig.utils.st_meta import read_header
    hdr=read_header(path);result={};dtypes={'BF16':torch.bfloat16,'F16':torch.float16,'F32':torch.float32}
    with open(path,'rb') as f:
        offset=8+struct.unpack('<Q',f.read(8))[0]
        for raw,meta in hdr.items():
            if raw=='__metadata__':continue
            k=raw
            for prefix in ('model.diffusion_model.','diffusion_model.'):
                if k.startswith(prefix):k=k[len(prefix):];break
            if k=='rope.bands' or k.endswith('.comfy_attention.config'):continue
            require(meta['dtype'] in dtypes,'BF16 oracle requires plain float checkpoint')
            a,z=meta['data_offsets'];f.seek(offset+a);buf=np.fromfile(f,dtype=np.uint8,count=z-a)
            require(buf.size==z-a,'Truncated checkpoint tensor')
            t=torch.from_numpy(buf).view(dtypes[meta['dtype']]).reshape(meta['shape']).to(torch.bfloat16)
            entries=[(k,t)]
            if k.endswith('.proj.qkv.weight'):
                require(t.ndim==2 and t.shape[0]%3==0,'Wrong fused QKV layout')
                entries=[(k[:-len('qkv.weight')]+part+'.weight',v) for part,v in zip('qkv',t.chunk(3,dim=0))]
            for key,v in entries:
                require(key not in result,'Duplicate checkpoint key '+key);result[key]=tensor_hash(v)
            del entries,t,buf
    return result
