import copy
from pathlib import Path
import sys
import pytest
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).parent))
from dynamics_common import tensor_hash,base_hash,hash_summary,compare_tensors,close,rotation_stats,file_bf16_hash,validate_extra_state
from dynamics_replay import replay
from gate_dynamics import set_flag
from fizgig.training.muon import BatchedMuon
from fizgig.oftv2.rotation import OFTv2Rotation


def test_hash_and_mutation():
    m=torch.nn.Linear(4,4).requires_grad_(False);a=base_hash(m);assert hash_summary(a,a)['match']
    with torch.no_grad():m.weight[0,0]+=1
    b=base_hash(m);assert not hash_summary(a,b)['match'];assert hash_summary(a,b)['mismatch_examples']==['weight']
    assert tensor_hash(torch.ones(4,dtype=torch.bfloat16))!=tensor_hash(torch.ones(4,dtype=torch.float32))


def test_bf16_oracle(tmp_path):
    f=tmp_path/'test.safetensors';t=torch.arange(24,dtype=torch.float32).reshape(6,4);name='layers.0.proj.'
    save_file({'model.diffusion_model.'+name+'qkv.weight':t,'diffusion_model.norm.weight':torch.ones(4,dtype=torch.bfloat16),'rope.bands':torch.zeros(2)},str(f))
    h=file_bf16_hash(f);assert h=={**{name+k+'.weight':tensor_hash(x.bfloat16()) for k,x in zip('qkv',t.chunk(3))},'norm.weight':tensor_hash(torch.ones(4,dtype=torch.bfloat16))}


def test_compare_and_threshold():
    a={'x':torch.ones(3),'y':torch.ones(2)};b={'x':torch.ones(3),'y':torch.ones(2)};m=compare_tensors(a,b);assert m['exact'] and close(m)
    b['x'][0]=-1;assert not close(compare_tensors(a,b));b['x'][0]=float('nan')
    with pytest.raises(RuntimeError):compare_tensors(a,b)


@pytest.mark.parametrize('b',[8,16,32,64])
def test_rotation_stats(b):
    t=torch.full((2,b*(b-1)//2),1e-5);s=rotation_stats({'x':t},b);assert s['generator_frobenius']['count']==2;assert s['exact_cayley_error']['max']<1e-4


def test_native_muon_state_and_resume():
    torch.manual_seed(8);p=torch.nn.Parameter(torch.zeros(4,28));o=BatchedMuon([p],lr=5e-5,adjust_lr_fn='match_rms_adamw');p.grad=torch.randn_like(p);o.step();sd=copy.deepcopy(o.state_dict())
    q=torch.nn.Parameter(p.detach().clone());new=BatchedMuon([q],lr=5e-5,adjust_lr_fn='match_rms_adamw');validate_extra_state(sd,new,1);new.load_state_dict(sd)
    g=torch.randn_like(p);p.grad=g.clone();q.grad=g.clone();o.step();new.step();torch.testing.assert_close(p,q,rtol=0,atol=0)
    bad=copy.deepcopy(sd);bad['state'][0]['momentum_buffer']=torch.ones(1)
    with pytest.raises(RuntimeError):validate_extra_state(bad,new,1)
    bad=copy.deepcopy(sd);bad['state'][0]['momentum_buffer'][0,0]=float('nan')
    with pytest.raises(RuntimeError):validate_extra_state(bad,new,1)
    bad=copy.deepcopy(sd);bad['param_groups'][0]['lr']=.01
    with pytest.raises(RuntimeError):validate_extra_state(bad,new,1)


def test_adafactor_state_shapes():
    p=torch.empty((4,28),device='meta');g={'params':[p],'lr':5e-5,'relative_step':False,'scale_parameter':False,'beta1':None};proxy=type('Adafactor',(),{})();proxy.param_groups=[g]
    sd={'param_groups':[{**g,'params':[0]}],'state':{0:{'step':2,'exp_avg_sq_row':torch.ones(4),'exp_avg_sq_col':torch.ones(28),'RMS':torch.tensor(.1)}}};validate_extra_state(sd,proxy,2)
    bad=copy.deepcopy(sd);bad['state'][0]['exp_avg_sq_col'][0]=-1
    with pytest.raises(RuntimeError):validate_extra_state(bad,proxy,2)
    with pytest.raises(RuntimeError):validate_extra_state(sd,proxy,1)


@pytest.mark.parametrize('opt,lr,args',[('adamw',5e-5,'fused=False'),('muon',5e-5,'adjust_lr_fn=match_rms_adamw'),('prodigy',1.,'d_coef=1.0')])
def test_replay(opt,lr,args):
    g=torch.Generator().manual_seed(12);r=replay({'a':torch.randn(4,28,generator=g),'b':torch.randn(8,28,generator=g)},opt,lr,args,steps=8);assert r['resume']['relative_l2']<=1e-6


def test_cli_replacement():
    cmd=['python','x','--lr','1'];set_flag(cmd,'--lr',2);set_flag(cmd,'--block',16);assert cmd==['python','x','--lr','2','--block','16']
    with pytest.raises(RuntimeError):set_flag(['--lr','1','--lr','2'],'--lr',3)


def test_bf16_stream_actual_moss_tiny(monkeypatch,tmp_path):
    from fizgig.moss_image import model
    from fizgig.moss_image.driver import MOSSImageDriver
    from dynamics_probe import install_bf16_stream
    cfg=dict(dim=64,ffn_dim=128,num_heads=4,num_layers=2,text_dim=64,freq_dim=64,latent_channels=16)
    monkeypatch.setattr(model,'MOSS_CONFIG',cfg)
    source=model.MOSSImageDiT(**cfg).bfloat16().requires_grad_(False)
    sd=source.state_dict();sd=dict(sd)
    for i in range(2):
        prefix=f'layers.{i}.proj.';sd[prefix+'qkv.weight']=torch.cat([sd.pop(prefix+x+'.weight') for x in 'qkv'],dim=0)
    f=tmp_path/'moss.safetensors';save_file(sd,str(f))
    old=MOSSImageDriver.load_dit
    try:
        install_bf16_stream();loaded=MOSSImageDriver.load_dit(None,str(f),'cpu')
        assert base_hash(loaded)==base_hash(source)==file_bf16_hash(f)
    finally:MOSSImageDriver.load_dit=old


def test_observation_hooks_actual_optimizer(monkeypatch,tmp_path):
    from fizgig.families.lora import FamilyLoRA
    from fizgig.moss_image.model import MOSSImageDiT
    from fizgig.families.moss_image import MOSS_IMAGE
    from fizgig.training import optimizers
    from fizgig.moss_image.driver import MOSSImageDriver
    from dynamics_probe import install_observation
    for obj,attr in [(FamilyLoRA,'add_trainable'),(optimizers,'create_optimizer'),(MOSSImageDriver,'training_loss'),(torch.Tensor,'backward'),(torch.nn.utils,'clip_grad_norm_')]:monkeypatch.setattr(obj,attr,getattr(obj,attr))
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a,**k:None)
    finish=install_observation(tmp_path,True,True,True)
    driver=MOSS_IMAGE.load_driver();driver.set_options({})
    dit=MOSSImageDiT(dim=64,ffn_dim=128,num_heads=4,num_layers=2,text_dim=64,freq_dim=64,latent_channels=16).requires_grad_(False)
    net=FamilyLoRA(dit,driver,device='cpu');net.add_trainable(1,1,kind='oftv2',oftv2_block_size=16)
    opt,_=optimizers.create_optimizer('adamw',net.parameters(),5e-5,'fused=False')
    for _ in range(4):sum(p.sum() for p in net.parameters()).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();finish()
    from dynamics_common import read_trace
    state=read_trace(tmp_path);assert state['trace']==[f'backward_{i:02d}' for i in range(1,5)]+['first_postclip_gradient','first_updated_weights'];assert state['updates']==1 and state['base_after']['match'];assert state['update_metrics'][0]['postclip_grad_norm']<=1.001
