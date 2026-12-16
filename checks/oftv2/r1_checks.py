"""Gate 4B3-R1 independent math and statistical screening helpers."""
from __future__ import annotations
import argparse, json, math, traceback
from pathlib import Path
import sys
_ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(_ROOT/"src"),str(Path(__file__).resolve().parent)]
import torch
from dynamics_common import require, compare_tensors, close


def compare(a,b):
    return compare_tensors({k:v.detach().float().cpu() for k,v in a.items()}, {k:v.detach().float().cpu() for k,v in b.items()})


def rotation_oracle(device='cpu', dtype=torch.float32, b=16):
    from fizgig.oftv2.rotation import OFTv2Rotation
    from torch.utils.checkpoint import checkpoint
    g=torch.Generator().manual_seed(773)
    x0=torch.randn(2,37,b*4,generator=g).to(device,dtype)
    w0=torch.randn(4,b*(b-1)//2,generator=g).to(device)*.005
    upstream=torch.randn(x0.shape,generator=g).to(device,dtype)
    i,j=torch.triu_indices(b,b,1)
    basis=torch.zeros(len(i),b,b,dtype=torch.float64)
    basis[torch.arange(len(i)),i,j]=1;basis[torch.arange(len(i)),j,i]=-1
    def actual(recompute):
        m=OFTv2Rotation(b*4,b,device=device)
        with torch.no_grad():m.weight.copy_(w0)
        x=x0.clone().requires_grad_(); y=checkpoint(m,x,use_reentrant=False) if recompute else m(x)
        gx,gw=torch.autograd.grad(y,(x,m.weight),upstream)
        return dict(y=y,gx=gx,gw=gw)
    x=x0.cpu().double().requires_grad_();w=w0.cpu().double().requires_grad_()
    q=torch.einsum('np,pij->nij',w,basis);eye=torch.eye(b,dtype=torch.float64)
    r=torch.block_diag(*[eye+2*z+2*torch.linalg.matrix_power(z,2)+2*torch.linalg.matrix_power(z,3)+torch.linalg.matrix_power(z,4) for z in q])
    y=x@r;gx,gw=torch.autograd.grad(y,(x,w),upstream.cpu().double());ref=dict(y=y,gx=gx,gw=gw)
    a,c,d=actual(False),actual(False),actual(True)
    scores={k:compare({k:a[k]},{k:ref[k]}) for k in a}
    tol=.025 if dtype==torch.bfloat16 else .0001
    require(all(close(v,.999 if dtype==torch.bfloat16 else .99999,tol) for v in scores.values()),'Rotation reference mismatch')
    rec=compare(a,d);require(close(rec,.999,tol),'Checkpointed rotation mismatch')
    return dict(reference=scores,repeat=compare(a,c),checkpoint=rec)


def representative_rotation(device, dim):
    from fizgig.oftv2.rotation import OFTv2Rotation
    from torch.utils.checkpoint import checkpoint
    g=torch.Generator().manual_seed(173);x0=torch.randn(1,1032,dim,generator=g).to(device,torch.bfloat16);up=torch.randn(x0.shape,generator=g).to(device,torch.bfloat16)
    m=OFTv2Rotation(dim,16,device=device)
    def run(recompute):
        x=x0.clone().requires_grad_();y=checkpoint(m,x,use_reentrant=False) if recompute else m(x)
        gx,gw=torch.autograd.grad(y,(x,m.weight),up)
        require(torch.equal(x,y),'Identity rotation changed activation')
        return dict(gx=gx,gw=gw)
    a,b,c=run(False),run(False),run(True);r=compare(a,b);ck=compare(a,c)
    require(close(r,.999,.03) and close(ck,.999,.03),'Representative rotation backward mismatch')
    return dict(repeat=r,checkpoint=ck)


def attention_probe(device, backend, masked=False):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    gen=torch.Generator().manual_seed(91);tokens=272 if device=='cpu' or masked else 1032;shape=(1,24,tokens,128)
    args=[torch.randn(shape,generator=gen).to(device,torch.bfloat16) for _ in range(4)]
    mask=torch.ones((1,1,1,tokens),device=device,dtype=torch.bool) if masked else None
    if mask is not None:mask[..., -7:]=False
    def run(kind,dtype):
        q,k,v=[t.to(dtype).clone().requires_grad_() for t in args[:3]]
        with sdpa_kernel([kind]):
            y=sdpa(q,k,v,attn_mask=mask);grads=torch.autograd.grad(y,(q,k,v),args[3].to(dtype))
        return dict(y=y,q=grads[0],k=grads[1],v=grads[2])
    kind=getattr(SDPBackend,backend)
    a=run(kind,torch.bfloat16);b=run(kind,torch.bfloat16);ref=run(SDPBackend.MATH,torch.float32)
    scores={k:compare({k:a[k]},{k:ref[k]}) for k in a}
    return dict(reference=scores,repeat=compare(a,b),reference_pass=all(close(v,.995,.05) for v in scores.values()))


def linear_probe(device,weight_only=False):
    from fizgig.modules import int8_train as it
    gen=torch.Generator().manual_seed(671)
    w=torch.randint(-127,128,(64,128),generator=gen,dtype=torch.int8).to(device)
    scale=torch.rand(1,64,generator=gen).to(device)*.01+.001
    x0=torch.randn(32,128,generator=gen).to(device,torch.bfloat16);up=torch.randn(32,64,generator=gen).to(device,torch.bfloat16)
    lin=torch.nn.Linear(128,64,bias=False,device=device).requires_grad_(False);lin.weight.data=w;lin.register_buffer('_int8_wscale',scale)
    def run():
        x=x0.clone().requires_grad_();before=it._FALLBACK_COUNT
        y=(it.int8_weight_only_forward if weight_only else it.int8_train_forward)(lin,x)
        gx,=torch.autograd.grad(y,x,up);require(it._FALLBACK_COUNT==before,'Unexpected INT8 fallback')
        return dict(y=y,gx=gx)
    a=run();b=run();wd=w.to(torch.bfloat16)*scale.T.to(torch.bfloat16)
    if weight_only:y=x0@wd.T
    else:
        # Independent integer accumulator on CPU, then reproduce BF16 scale order.
        s=x0.abs().amax(-1,keepdim=True).clamp_min(1e-8).float()/127
        q=(x0.float()/s).round().clamp(-127,127).to(torch.int32)
        y=(q.cpu()@w.cpu().int().T).to(device,torch.bfloat16)*s.to(torch.bfloat16)*scale.to(torch.bfloat16)
    ref=dict(y=y,gx=up@wd);scores={k:compare({k:a[k]},{k:ref[k]}) for k in a}
    require(all(close(v,.999,.015) for v in scores.values()),'Frozen INT8 forward/backward reference mismatch')
    return dict(reference=scores,repeat=compare(a,b))


def first_update(folder, eps=1e-8, lr=5e-5, clip=1.):
    from safetensors.torch import load_file
    path=Path(folder);raw=load_file(str(path/'backward_04.safetensors'));g=load_file(str(path/'first_postclip_gradient.safetensors'));w=load_file(str(path/'first_updated_weights.safetensors'))
    norm=math.sqrt(sum(v.double().square().sum().item() for v in raw.values()));coef=min(1.,clip/(norm+1e-6)) if clip else 1.
    clip_ref=compare_tensors(g,{k:v*coef for k,v in raw.items()})
    update_ref=compare_tensors(w,{k:-lr*v/(v.abs()+eps) for k,v in g.items()})
    return dict(raw_norm=norm,clip_reference=clip_ref,update_reference=update_ref,pass_reference=close(clip_ref,.99999,.001) and close(update_ref,.99999,.001))


def epsilon_replay(a,b,lr=5e-5):
    from safetensors.torch import load_file
    x,y=(load_file(str(Path(p)/'first_postclip_gradient.safetensors')) for p in (a,b))
    require(set(x)==set(y),'Gradient replay layouts differ')
    rows=[]
    for eps in (1e-8,1e-6,1e-5,1e-4):
        aa={k:-lr*g/(g.abs()+eps) for k,g in x.items()};bb={k:-lr*g/(g.abs()+eps) for k,g in y.items()}
        row=compare_tensors(aa,bb);row.update(epsilon=eps,sign_disagreement=sum(int(((x[k].sign()*y[k].sign())<0).sum()) for k in x)/sum(g.numel() for g in x.values()));rows.append(row)
    return rows


def behavior(a,b):
    # A provisional stability screen, NOT a test of statistical equivalence.
    la,lb=a['loss'],b['loss'];require(len(la)==len(lb) and len(la)>0,'Loss count mismatch')
    xa=[x['l'] for x in la];xb=[x['l'] for x in lb];ma=sum(xa)/len(xa);mb=sum(xb)/len(xb)
    mean=abs(ma-mb)/max(abs(ma),1e-6);point=max(abs(x-y)/max(abs(x),1e-6) for x,y in zip(xa,xb))
    da=a['final']['rotation']['rotation_displacement']['median'];db=b['final']['rotation']['rotation_displacement']['median'];ratio=db/max(da,1e-20)
    return dict(mean_a=ma,mean_b=mb,mean_relative_error=mean,max_relative_loss_error=point,median_displacement_ratio=ratio,screen_pass=mean<=.05 and point<=.15 and .5<=ratio<=2.)


def gradient_screen(trace):
    first=trace['snapshots']['backward_01']
    return all(x['match'] and abs(x['loss_a']-x['loss_b'])/max(abs(x['loss_a']),1e-6)<=.005 for x in trace['inputs']) and all(close(trace['snapshots'][k],.999,.03) for k in ['backward_01','backward_02','backward_03','backward_04','first_postclip_gradient']) and first['norm_a']>0


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',required=True,type=Path);p.add_argument('--cpu',action='store_true');p.add_argument('--skip-int8',action='store_true');a=p.parse_args();device='cpu' if a.cpu else 'cuda';torch.set_num_threads(2)
    r=dict(status='RUNNING',core={},attention={},attention_masked={})
    try:
        for dtype in (torch.float32,torch.bfloat16):r['core'][str(dtype)]=rotation_oracle(device,dtype)
        if not a.cpu:
            for dim in (3072,8192):r['core']['rotation_identity_'+str(dim)]=representative_rotation(device,dim)
            if not a.skip_int8:
                for wo in (False,True):r['core']['int8_weight_only' if wo else 'int8_w8a8']=linear_probe(device,wo)
            for backend in ('MATH','CUDNN_ATTENTION','EFFICIENT_ATTENTION','FLASH_ATTENTION'):
                try:r['attention'][backend]=dict(status='PASS',**attention_probe(device,backend))
                except Exception as exc:
                    if isinstance(exc,torch.OutOfMemoryError) or any(x in str(exc).lower() for x in ('illegal memory','device-side assert','internal assert','launch failure')):raise
                    r['attention'][backend]=dict(status='UNAVAILABLE_OR_FAILED',error=str(exc))
            for backend in ('MATH','CUDNN_ATTENTION','EFFICIENT_ATTENTION'):
                try:r['attention_masked'][backend]=dict(status='PASS',**attention_probe(device,backend,masked=True))
                except Exception as exc:
                    if isinstance(exc,torch.OutOfMemoryError) or any(x in str(exc).lower() for x in ('illegal memory','device-side assert','internal assert','launch failure')):raise
                    r['attention_masked'][backend]=dict(status='UNAVAILABLE_OR_FAILED',error=str(exc))
            require(r['attention']['MATH']['status']=='PASS' and r['attention']['MATH']['reference_pass'],'Math attention reference failed')
            require(all(x.get('reference_pass',True) for x in r['attention'].values()),'Available attention backend failed reference')
        r['status']='PASS_CORE_REFERENCES';return 0
    except Exception:r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True);return 1
    finally:a.report.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');print(r['status'],flush=True)

if __name__=='__main__':raise SystemExit(main())
