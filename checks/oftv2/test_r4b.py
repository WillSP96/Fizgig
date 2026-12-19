"""R4B CPU regressions. Tiny actual MOSS network; no private fixtures or GPU required."""
import math
import torch
import pytest
from safetensors.torch import save_file,load_file
from safetensors import safe_open
from fizgig.oftv2.rotation import OFTv2Rotation
from fizgig.oftv2.r4b import checkpoint_provenance,validate_options
from fizgig.oftv2.trainer import contract,check_rotation_health
from fizgig.oftv2.serialization import save_adapters,load_adapters
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.moss_image.model import MOSSImageDiT
from fizgig.families.lora import FamilyLoRA
from fizgig.families.driver import weighted_loss,with_prior,prior_base
from fizgig.training.ema import EMAWeights


def net(**kw):
    driver=MOSS_IMAGE.load_driver();driver.set_options({});m=MOSSImageDiT(dim=64,ffn_dim=128,num_heads=4,num_layers=2,text_dim=64,freq_dim=64,latent_channels=16).requires_grad_(False)
    n=FamilyLoRA(m,driver,device='cpu');n.add_trainable(4,4,kind='oftv2',oftv2_block_size=16,**kw);return n

@pytest.mark.parametrize('scaled',[False,True])
def test_fp32_reference(scaled):
    torch.manual_seed(1);r=OFTv2Rotation(32,16,compute='fp32',scaled=scaled);r.weight.data.normal_(0,.01);x=torch.randn(4,32).bfloat16().requires_grad_()
    u=torch.zeros(2,16,16);ix=torch.triu_indices(16,16,1);u[:,ix[0],ix[1]]=r.weight;q=u-u.mT
    if scaled:q=q/(2*math.sqrt(15))
    rr=torch.eye(16)+2*q+2*q@q+2*q@q@q+q@q@q@q
    ref=(x.float()@torch.block_diag(*rr)).bfloat16()
    with torch.autocast('cpu',dtype=torch.bfloat16):actual=r(x)
    torch.testing.assert_close(ref,actual,atol=0,rtol=0);g=torch.autograd.grad(actual.float().square().mean(),r.weight,retain_graph=True)[0];h=torch.autograd.grad(ref.float().square().mean(),r.weight)[0];torch.testing.assert_close(g,h,atol=2e-6,rtol=1e-4)
    assert actual.dtype==torch.bfloat16 and r(x,0.) is x

@pytest.mark.parametrize('target,shared,projections,unique', [('full',False,12,12),('full',True,12,8),('attention',False,8,8),('attention',True,8,4)])
def test_targets_and_shared(target,shared,projections,unique,tmp_path):
    n=net(oftv2_targets=target,oftv2_shared_qkv=shared,oftv2_scaled=True);assert len(n.oftv2_adapters())==projections and len(n.parameters())==unique and len({id(p) for p in n.parameters()})==unique
    assert len(contract(n)['parameters'])==unique
    for p in n.parameters():p.data.normal_(0,.01)
    path=tmp_path/'weights.safetensors';n.save(path);fresh=net(oftv2_targets=target,oftv2_shared_qkv=shared,oftv2_scaled=True);fresh.load_trainable(path)
    data=load_file(str(path));assert len(data)==2*projections
    for a,b in zip(n.parameters(),fresh.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    if shared:
        q,k,v=[n.oftv2_adapters()[f'diffusion_model.layers.0.proj.{x}'] for x in ('q','k','v')];assert q is k is v
        x=torch.randn(2,64);loss=sum(n.wrapped[f'layers.0.proj.{p}'](x).square().mean() for p in ('q','k','v'));loss.backward();assert q.weight.grad is not None and q.weight.grad.abs().sum()>0
        bad='diffusion_model.layers.0.proj.k.oft_R.weight';data[bad]=data[bad]+1
        with safe_open(str(path),framework='pt') as f:md=f.metadata()
        save_file(data,str(tmp_path/'bad.safetensors'),metadata=md)
        with pytest.raises(ValueError,match='Shared QKV'):fresh.load_trainable(tmp_path/'bad.safetensors')
        for a,b in zip(n.parameters(),fresh.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    with pytest.raises(ValueError):net(oftv2_targets=target,oftv2_shared_qkv=shared).load_trainable(path)


def test_dropout_checkpoint_replay():
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(2);r=OFTv2Rotation(128,16,dropout=.5);r.weight.data.normal_(0,.03);x=torch.randn(3,128,requires_grad=True)
    torch.manual_seed(37);a=r(x);ga=torch.autograd.grad(a.square().mean(),r.weight)[0]
    torch.manual_seed(37);b=checkpoint(r,x,use_reentrant=False);gb=torch.autograd.grad(b.square().mean(),r.weight)[0]
    torch.testing.assert_close(a,b,atol=0,rtol=0);torch.testing.assert_close(ga,gb,atol=0,rtol=0)
    assert ((a==x).reshape(3,8,16).all(-1)).any();assert not torch.equal(a,x)
    r.eval();assert torch.equal(r(x),r(x));assert not torch.equal(a,r(x))
    r.train()
    with torch.no_grad():assert torch.equal(r(x),r(x))

@pytest.mark.parametrize('scaled',[False,True])
def test_cap_and_health(scaled):
    r=OFTv2Rotation(64,16,scaled=scaled);r.weight.data.fill_(1.);r.project_generator(.003);assert r.diagnostics()['max_generator_frobenius']<=.003001
    n=net();n.parameters()[0].data.fill_(1.)
    with pytest.raises(RuntimeError,match='threshold'):check_rotation_health(n)


def test_source_policy(tmp_path):
    good=tmp_path/'good.safetensors';save_file({'layer.weight':torch.ones(2,2,dtype=torch.bfloat16),'other.weight':torch.ones(2,2),'bias':torch.ones(2)},str(good));assert checkpoint_provenance(good)['bf16_matrices']==1
    for dtype in (torch.int8,torch.float16,torch.float32):
        bad=tmp_path/'bad.safetensors';save_file({'layer.weight':torch.ones(2,2,dtype=dtype)},str(bad))
        with pytest.raises(ValueError):checkpoint_provenance(bad)
    save_file({'layer.weight':torch.ones(2,2,dtype=torch.bfloat16),'layer.comfy_quant':torch.zeros(4,dtype=torch.uint8)},str(bad))
    with pytest.raises(ValueError,match='Prequantized'):checkpoint_provenance(bad)


def test_options():
    args=[True,'int8',36,True,0.,'int8','bf16',False,'full',False,0.,0.];assert validate_options(*args)=={}
    for i,value in [(1,'auto'),(2,-1),(3,False),(5,'int8'),(6,'fp32')]:
        bad=args.copy();bad[4]=1.;bad[i]=value
        if i in (1,2,3):
            with pytest.raises(ValueError):validate_options(*bad)
        else:assert validate_options(*bad)['mask_prior']==1.
    bad=args.copy();bad[9]=True;bad[10]=.1
    with pytest.raises(ValueError):validate_options(*bad)
    bad=args.copy();bad[5]='bf16';assert validate_options(*bad)=={'activation':'bf16'}


def test_prior_loss():
    m=torch.tensor([[1.,.02]]);e=torch.tensor([[4.,9.]],requires_grad=True);p=type('Prior',(),{'weight':1.})()
    a=weighted_loss(e,m);out=with_prior(a,p,torch.zeros_like(e),e,m);torch.testing.assert_close(out,a+e[0,1]);out.backward();assert e.grad[0,1]>e.grad[0,0]


def test_shared_optimizer_ema_roundtrip(tmp_path):
    n=net(oftv2_targets='attention',oftv2_shared_qkv=True,oftv2_scaled=True);opt=torch.optim.AdamW(n.parameters(),lr=1e-4);ema=EMAWeights(n,.98)
    for p in n.parameters():p.grad=torch.ones_like(p)
    opt.step();ema.update();assert len(opt.state)==len(ema.shadow)==4
    n.save(tmp_path/'raw.safetensors');fresh=net(oftv2_targets='attention',oftv2_shared_qkv=True,oftv2_scaled=True);fresh.load_trainable(tmp_path/'raw.safetensors');op2=torch.optim.AdamW(fresh.parameters(),lr=1e-4);op2.load_state_dict(opt.state_dict());em2=EMAWeights(fresh,.98);em2.load_state_dict(ema.state_dict());assert len(op2.state)==len(em2.shadow)==4
    for a,b in zip(n.parameters(),fresh.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
