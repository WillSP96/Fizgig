"""CPU coverage of production adapter manager, export and resume contract."""
import copy
import json
from pathlib import Path
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from fizgig.families.lora import FamilyLoRA
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.moss_image.model import MOSSImageDiT
from fizgig.oftv2.trainer import contract, validate, validate_resume, validate_optimizer_state, restore_schedule
from fizgig.training.ema import EMAWeights


def network():
    driver = MOSS_IMAGE.load_driver()
    driver.set_options({})
    model = MOSSImageDiT(dim=64, ffn_dim=128, num_heads=4, num_layers=2,
                        text_dim=64, freq_dim=64, latent_channels=16).requires_grad_(False)
    net = FamilyLoRA(model, driver, device='cpu')
    net.add_trainable(32, 32, kind='oftv2', oftv2_block_size=16)
    return net


def update(net, opt, ema, sched):
    opt.zero_grad(set_to_none=True)
    for p in net.parameters(): p.grad = torch.full_like(p, 0.1)
    opt.step(); sched.step(); ema.update()


def test_export_and_weight_restart(tmp_path):
    net = network()
    assert len(net.parameters()) == 12
    assert all(p.dtype == torch.float32 for p in net.parameters())
    with torch.no_grad():
        for p in net.parameters(): p.normal_(0, 0.01)
    path = str(tmp_path / 'raw.safetensors')
    net.save(path, {'title': 'test'}, dtype=torch.bfloat16)
    with safe_open(path, framework='pt') as f:
        assert len(f.keys()) == 12
        assert all(k.startswith('diffusion_model.layers.') and k.endswith('.oft_R.weight') for k in f.keys())
        assert f.metadata()['title'] == 'test'
        assert f.metadata()['oftv2_block_size'] == '16'
        assert all(f.get_tensor(k).dtype == torch.float32 for k in f.keys())
    fresh = network()
    assert fresh.load_trainable(path) == 12
    for p,q in zip(net.parameters(),fresh.parameters()): torch.testing.assert_close(p,q,rtol=0,atol=0)
    with pytest.raises(ValueError): fresh.read_file(path)
    with pytest.raises(ValueError): fresh.add_file(path,'mixed')
    bad = tmp_path/'bad.safetensors'
    with safe_open(path, framework='pt') as f:
        sd = {k:f.get_tensor(k) for k in f.keys()}; md=f.metadata()
    sd.pop(next(iter(sd)))
    save_file(sd,str(bad),metadata=md)
    with pytest.raises(ValueError): fresh.load_trainable(bad)
    for p,q in zip(net.parameters(),fresh.parameters()): torch.testing.assert_close(p,q,rtol=0,atol=0)


def test_resume_contract_and_scheduler(tmp_path):
    net=network(); opt=torch.optim.AdamW(net.parameters(),lr=0.001); ema=EMAWeights(net,0.98)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:1-n/4)
    for _ in range(2): update(net,opt,ema,sched)
    c=contract(net,epochs=2,steps_per_epoch=5,accum=4)
    meta={'architecture':'mossimage','epoch':1,'global_step':5,'optimizer':'AdamW','oftv2':c,'oftv2_scheduler':sched.state_dict()}
    meta=json.loads(json.dumps(meta))
    torch.save(ema.state_dict(),tmp_path/'ema.pt'); torch.save({'torch':torch.get_rng_state()},tmp_path/'rng.pt')
    fresh=network(); new_opt=torch.optim.AdamW(fresh.parameters(),lr=0.001); new_ema=EMAWeights(fresh,0.98)
    validate_resume(meta,contract(fresh,epochs=2,steps_per_epoch=5,accum=4),new_opt,new_ema,tmp_path,'mossimage')
    sd=copy.deepcopy(opt.state_dict()); validate_optimizer_state(sd,new_opt)
    path=str(tmp_path/'raw.safetensors');net.save(path);fresh.load_trainable(path)
    new_opt.load_state_dict(sd);new_ema.load_state_dict(torch.load(tmp_path/'ema.pt',weights_only=True))
    new_sched=torch.optim.lr_scheduler.LambdaLR(new_opt,lambda n:1-n/4)
    restore_schedule(new_sched,new_opt,meta)
    assert new_opt.param_groups[0]['lr']==opt.param_groups[0]['lr']
    update(net,opt,ema,sched);update(fresh,new_opt,new_ema,new_sched)
    for p,q in zip(net.parameters(),fresh.parameters()):torch.testing.assert_close(p,q,rtol=0,atol=0)
    for p,q in zip(ema.shadow,new_ema.shadow):torch.testing.assert_close(p,q,rtol=0,atol=0)
    for bad in ({**c,'block_size':8},{**c,'settings':{**c['settings'],'accum':1}}):
        with pytest.raises(ValueError):validate_resume(meta,bad,new_opt,new_ema,tmp_path,'mossimage')
    broken=copy.deepcopy(sd);broken['state'][0]['exp_avg']=torch.zeros(1)
    with pytest.raises(ValueError):validate_optimizer_state(broken,new_opt)


def test_config_guard():
    args=['moss_image',16,'int8',36,'adamw',0.98,'off',None,None,{}]
    validate(*args)
    auto=args.copy();auto[2:4]=['auto',-1];validate(*auto)
    for i,value in [(0,'klein'),(1,3),(2,'nf4'),(3,-2),(4,'automagic4'),(5,'short'),(6,'on'),(9,{'preview':True})]:
        bad=args.copy();bad[i]=value
        with pytest.raises(ValueError):validate(*bad)


@pytest.mark.parametrize('nested', [False, True])
def test_bnb_state_formats_and_integrity(nested):
    from fizgig.oftv2.trainer import optimizer_moments
    # Deliberately no bitsandbytes dependency; simulate its serialized tensor schema.
    AdamW8bit = type('AdamW8bit', (), {})
    opt = AdamW8bit()
    param = torch.nn.Parameter(torch.zeros(192, 120))
    opt.param_groups = [{'params': [param]}]
    quant = {'state1': torch.zeros_like(param, dtype=torch.uint8),
             'state2': torch.ones_like(param, dtype=torch.uint8),
             'qmap1': torch.linspace(-1, 1, 256), 'qmap2': torch.linspace(0, 1, 256),
             'absmax1': torch.ones(180), 'absmax2': torch.ones(180)}
    entry = {'step': 2, '__bnb_optimizer_quant_state__': quant} if nested else {'step': 2, **quant}
    sd = {'state': {0: entry}, 'param_groups': [{'params': [0]}]}
    validate_optimizer_state(sd, opt, expected_updates=2)
    assert ('state1' in entry) != nested
    assert optimizer_moments(entry)['state1'] is quant['state1']
    for key, value in [('state1', torch.zeros(1, dtype=torch.uint8)), ('state2', torch.zeros_like(param)),
                       ('qmap1', torch.full((256,), float('nan'))), ('absmax2', torch.ones(3)),
                       ('absmax1', -torch.ones(180))]:
        bad = copy.deepcopy(sd)
        target = bad['state'][0]['__bnb_optimizer_quant_state__'] if nested else bad['state'][0]
        target[key] = value
        with pytest.raises(ValueError): validate_optimizer_state(bad, opt, expected_updates=2)
    with pytest.raises(ValueError): validate_optimizer_state(sd, opt, expected_updates=3)
    if nested:
        bad = copy.deepcopy(sd); bad['state'][0]['state1'] = quant['state1']
        with pytest.raises(ValueError): validate_optimizer_state(bad, opt)
        bad = copy.deepcopy(sd); bad['state'][0]['__bnb_optimizer_quant_state__'] = None
        with pytest.raises(ValueError): validate_optimizer_state(bad, opt)


def test_bnb_small_parameter_float_moments():
    opt = type('AdamW8bit', (), {})()
    p = torch.nn.Parameter(torch.zeros(2, 4))
    opt.param_groups = [{'params': [p]}]
    sd = {'state': {0: {'step': 1, 'state1': torch.zeros_like(p), 'state2': torch.zeros_like(p)}},
          'param_groups': [{'params': [0]}]}
    validate_optimizer_state(sd, opt, expected_updates=1)
