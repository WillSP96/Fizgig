"""Child-only diagnostic execution modes. Set CUDA deterministic env before torch imports."""
from __future__ import annotations
import os,sys
from pathlib import Path
mode=os.environ.get('FIZGIG_R1_MODE','normal')
if mode=='strict_math':os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from contextlib import nullcontext
from dynamics_common import require


def state_fingerprints(sd):
    from fizgig.oftv2 import trainer
    from dynamics_common import tensor_hash
    result=[]
    for group in sd['param_groups']:
        for ident in group['params']:
            entry=trainer.optimizer_moments(sd['state'][ident]);row={}
            for k,v in entry.items():
                if k=='__bnb_optimizer_quant_state__':continue
                if k=='step':row[k]=float(v)
                elif torch.is_tensor(v):row[k]=tensor_hash(v)
                elif isinstance(v,(int,float,bool,str,type(None))):row[k]=v
                else:raise RuntimeError('Unrecognized optimizer state value '+k)
            result.append(row)
    return result

def install(mode):
    from fizgig.moss_image import model
    from fizgig.moss_image.driver import MOSSImageDriver
    from fizgig.oftv2 import trainer
    from fizgig.families.lora import FamilyLoRA
    if mode=='strict_math':
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
    backend={'strict_math':SDPBackend.MATH,'math':SDPBackend.MATH,'cudnn':SDPBackend.CUDNN_ATTENTION,'efficient':SDPBackend.EFFICIENT_ATTENTION,'flash':SDPBackend.FLASH_ATTENTION}.get(mode)
    if backend is not None:
        # Override the inner masked path as well as the outer default SDPA context.
        model.sdpa_kernel=lambda *a,**kw:sdpa_kernel([backend])
    if mode=='weight_only':
        MOSSImageDriver.int8_weight_only=True
        old_add=FamilyLoRA.add_trainable
        def add(self,*args,**kwargs):
            ret=old_add(self,*args,**kwargs)
            ls=[m for m in self.dit.modules() if getattr(m,'_is_int8',False)]
            require(ls and all(m.forward.__name__=='int8_weight_only_forward' for m in ls),'Weight-only path not installed')
            print('[R1] weight-only linears:',len(ls),flush=True);return ret
        FamilyLoRA.add_trainable=add
    # Validate restored raw adapters before the first resumed forward. The existing
    # trainer also validates optimizer format, step counts and the resume contract.
    from safetensors.torch import load_file
    old_load=FamilyLoRA.load_trainable
    def load(self,path,*args,**kwargs):
        ret=old_load(self,path,*args,**kwargs)
        if self.kind=='oftv2' and Path(path).name=='lora.safetensors':
            saved=load_file(str(path));actual={k+'.oft_R.weight':m.weight.detach().cpu() for k,m in self.oftv2_adapters().items()}
            require(set(saved)==set(actual) and all(torch.equal(saved[k],actual[k]) for k in saved),'Resume raw weights differ from checkpoint')
            print('[R1] exact resumed adapter weights verified',flush=True)
        return ret
    FamilyLoRA.load_trainable=load
    from fizgig.training import optimizers
    old_create=optimizers.create_optimizer
    def create(*args,**kwargs):
        opt,label=old_create(*args,**kwargs);old_opt_load=opt.load_state_dict
        def restore(sd):
            expected=state_fingerprints(sd);ret=old_opt_load(sd)
            require(state_fingerprints(opt.state_dict())==expected,'Restored optimizer moments differ from checkpoint')
            print('[R1] exact resumed optimizer state verified',flush=True);return ret
        opt.load_state_dict=restore
        return opt,label
    optimizers.create_optimizer=create
    old=trainer.contract
    def contract(net,**settings):return old(net,**settings,qualification_r1_mode=mode)
    trainer.contract=contract
    print('[R1] mode='+mode+' deterministic='+str(torch.are_deterministic_algorithms_enabled()),flush=True)
    return sdpa_kernel([backend]) if backend is not None else nullcontext()

if __name__=='__main__':
    require(mode in ('normal','strict_math','math','cudnn','efficient','flash','weight_only'),'Unknown R1 diagnostic mode')
    with install(mode):
        from dynamics_probe import main
        main()
