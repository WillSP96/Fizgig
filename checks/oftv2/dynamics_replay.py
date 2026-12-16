"""Replay real first-update packed gradients on isolated optimizers, not a training-quality test."""
from __future__ import annotations
import argparse,copy,json,math,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from dynamics_common import require,compare_tensors


def replay(gradients,optimizer,lr,args,device='cpu',steps=32):
    import torch
    from fizgig.training.optimizers import create_optimizer
    keys=list(gradients)
    def make():
        ps=[torch.nn.Parameter(torch.zeros_like(gradients[k],device=device,dtype=torch.float32)) for k in keys]
        opt,label=create_optimizer(optimizer,ps,lr,args)
        require('fallback' not in label,'Optimizer fallback: '+label)
        return ps,opt,label
    def update(ps,opt,i):
        for j,(k,p) in enumerate(zip(keys,ps)):
            # A repeatable, nonconstant sequence, independent of optimizer parameters.
            g=gradients[k].to(device=device,dtype=torch.float32)
            gen=torch.Generator(device=device).manual_seed(7123+31*i+j)
            rms=g.square().mean().sqrt().clamp_min(1e-12)
            p.grad=g*(1+.2*math.sin(i*.7))+torch.randn(g.shape,device=device,generator=gen)*(.05*rms)
        opt.step()
        require(all(bool(torch.isfinite(p).all()) for p in ps),'Nonfinite replay parameter')
        opt.zero_grad(set_to_none=True)
    ps,opt,label=make();history=[];split=steps//2
    for i in range(split):
        update(ps,opt,i)
        if i in (0,3,7,split-1):history.append(dict(update=i+1,d=float(opt.param_groups[0].get('d',0)),rms=math.sqrt(sum(p.detach().square().sum().item() for p in ps)/sum(p.numel() for p in ps))))
    # Clone optimizer state, then serialize through BytesIO (same torch checkpoint format).
    import io
    buf=io.BytesIO();torch.save(opt.state_dict(),buf);buf.seek(0);sd=torch.load(buf,map_location='cpu',weights_only=True)
    fresh,other,_=make()
    with torch.no_grad():
        for p,q in zip(ps,fresh):q.copy_(p)
    other.load_state_dict(sd)
    for i in range(split,steps):
        update(ps,opt,i);update(fresh,other,i)
        if i in (split,steps-1):history.append(dict(update=i+1,d=float(opt.param_groups[0].get('d',0)),rms=math.sqrt(sum(p.detach().square().sum().item() for p in ps)/sum(p.numel() for p in ps))))
    metrics=compare_tensors({k:p.detach().cpu() for k,p in zip(keys,ps)},{k:p.detach().cpu() for k,p in zip(keys,fresh)})
    require(metrics['norm_a']>0 and metrics['relative_l2']<=1e-6,'Replay checkpoint restoration diverged')
    return dict(optimizer=optimizer,actual=opt.__class__.__name__,label=label,lr=lr,args=args,history=history,resume=metrics,
                shapes={k:list(gradients[k].shape) for k in keys})


def main():
    p=argparse.ArgumentParser();p.add_argument('--gradient',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--cpu',action='store_true');a=p.parse_args()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);allg=load_file(str(a.gradient));grads={}
    for shape in sorted({tuple(x.shape) for x in allg.values()}):
        for k,t in allg.items():
            if tuple(t.shape)==shape and bool(torch.count_nonzero(t)):
                grads[k]=t;break
    require(grads,'No nonzero replay gradients')
    device='cpu' if a.cpu or not torch.cuda.is_available() else 'cuda';result=dict(status='RUNNING',device=device,steps=32,trials=[])
    for name,opt,lr,args in [('adamw','adamw',5e-5,'fused=False weight_decay=0.01'),('muon','muon',5e-5,'adjust_lr_fn=match_rms_adamw weight_decay=0.01'),('adafactor','adafactor',5e-5,'relative_step=False scale_parameter=False warmup_init=False weight_decay=0.01'),('prodigy','prodigy',1.,'d_coef=1.0'),('prodigy_dcoef_half','prodigy',1.,'d_coef=0.5')]:
        try:t=replay(grads,opt,lr,args,device);t.update(name=name,status='PASS')
        except Exception:t=dict(name=name,status='FAIL',traceback=traceback.format_exc());print(t['traceback'],flush=True)
        result['trials'].append(t);print(name+': '+t['status'],flush=True)
        a.report.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    result['status']='PASS_REPLAY' if all(t['status']=='PASS' for t in result['trials']) else 'REPLAY_PARTIAL';a.report.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return 0 if result['status']=='PASS_REPLAY' else 1

if __name__=='__main__':raise SystemExit(main())
