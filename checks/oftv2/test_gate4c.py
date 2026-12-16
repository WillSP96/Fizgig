import argparse, ast, copy, os, sys, types
from pathlib import Path
import pytest
import torch
from fizgig.oftv2 import gui, planner, trainer
from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.training.optimizers import create_optimizer

@pytest.mark.parametrize('opt,lr,oa', [('muon',5e-5,'adjust_lr_fn=match_rms_adamw'),('prodigy',1.,'d_coef=1.0')])
def test_native_optimizer_state(opt,lr,oa):
    p=torch.nn.Parameter(torch.zeros(8,120));a,_=create_optimizer(opt,[p],lr,oa);trainer.validate_optimizer_configuration(a,opt)
    g=torch.Generator().manual_seed(42)
    for _ in range(4):p.grad=torch.randn(p.shape,generator=g);a.step()
    sd=a.state_dict();q=torch.nn.Parameter(p.detach().clone());b,_=create_optimizer(opt,[q],lr,oa)
    trainer.validate_optimizer_state(sd,b,4);b.load_state_dict(copy.deepcopy(sd))
    p.grad=q.grad=torch.randn(p.shape,generator=g);a.step();b.step();assert torch.equal(p,q)
    bad=copy.deepcopy(sd);bad['state'][0].pop(next(iter(bad['state'][0])))
    with pytest.raises(ValueError):trainer.validate_optimizer_state(bad,b,4)

@pytest.mark.parametrize('opt',['adamw','adamw8bit','muon','adafactor','prodigy'])
def test_gate_production_command(tmp_path,monkeypatch,opt):
    # Use the actual parser's function without importing the entire GPU stack in a CPU-only environment.
    sys.path.insert(0,str(Path(__file__).parent))
    from gate4c import real_fixture,build_command
    from PIL import Image
    root=Path(__file__).resolve().parents[2];m=types.ModuleType('fizgig.families.train');m.argparse=argparse;m.quant=types.SimpleNamespace(PRECISIONS=('bf16','int8','nf4'))
    tree=ast.parse((root/'src/fizgig/families/train.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='setup_parser')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<parser>','exec'),m.__dict__);monkeypatch.setitem(sys.modules,m.__name__,m)
    cfg=real_fixture(tmp_path/'data',((512,512),(384,640)))
    for image in cfg.parent.rglob('*-masklabel.png'):
        with Image.open(image) as im:assert im.getextrema()==(0,255)
    cmd=build_command(tmp_path/'model',tmp_path/'vae',tmp_path/'te',cfg,tmp_path/'out',(512,512),'int8',36,optimizer=opt,ema=True,preview=True,attention='math',strict=True)
    a=m.setup_parser().parse_args(cmd[2:]);assert a.lr_scheduler=='constant' and a.lr_warmup_steps==0 and a.sample_width==a.sample_height==512 and a.sample_steps==4
    assert a.learning_rate==(1. if opt=='prodigy' else 5e-5)
    assert a.ema_decay=='0.98' or float(a.ema_decay)==.98
    assert not a.sample_strengths and a.save_state

def test_numeric_settings_preset_and_reserve():
    d=get('moss_image');v={**form.DEFAULTS,'NETWORK_TYPE':gui.LABEL,'OFTV2_LOADER':'standard','OFTV2_ATTENTION':'math','OFTV2_DETERMINISTIC':True}
    p=form.to_preset(d,v);restored=form.apply_preset(d,{},p)
    for k in gui.NUMERIC_KEYS:assert restored[k]==v[k]
    assert not gui.NUMERIC_KEYS.intersection(form.state(d,v)['hidden'])
    assert gui.NUMERIC_KEYS.issubset(form.state(d,{**v,'NETWORK_TYPE':'LoRA (standard)'})['hidden'])
    assert planner.attention_reserve(1,'math',True)>planner.attention_reserve(.25,'math',True)>0
    assert planner.attention_reserve(1,'flash',True)==0

def test_scoped_determinism(monkeypatch):
    # MOSS model is only needed for the nested attention-context hook; test scoped restoration independently.
    from fizgig.oftv2.numerics import execution
    fake=types.ModuleType('fizgig.moss_image.model');fake.sdpa_kernel=lambda *a,**k:None;original=fake.sdpa_kernel
    from fizgig import moss_image
    monkeypatch.setattr(moss_image,'model',fake,raising=False)
    before=torch.are_deterministic_algorithms_enabled();old=os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    with pytest.raises(RuntimeError,match='test'):
        with execution('math',True):
            assert torch.are_deterministic_algorithms_enabled() and fake.sdpa_kernel is not original
            raise RuntimeError('test')
    assert torch.are_deterministic_algorithms_enabled()==before and fake.sdpa_kernel is original and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==old
