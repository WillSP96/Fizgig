"""CPU contract tests for Gate 4E. Actual model execution needs the reference GPU."""
import argparse, ast, json, sys, types
from pathlib import Path
import pytest
from PIL import Image
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).parent))
import gate4e as e
from inference_contract import expected

@pytest.mark.parametrize('shapes',[e.HALF,e.TWO])
def test_fixture(tmp_path,shapes):
    cfg=e.fixture(tmp_path/'a',shapes);assert cfg.is_file()
    for folder,(w,h) in zip((cfg.parent,cfg.parent/'rectangle'),shapes):
        images=folder/'images';assert len(list(images.glob('*.txt')))==8
        for i in range(8):
            stem=f'fixture{i:02}';img=Image.open(images/(stem+'.png'));mask=Image.open(images/(stem+'-masklabel.png'));assert img.size==mask.size==(w,h);assert mask.getextrema()==(0,255)
            assert 'veylora lantern' in (images/(stem+'.txt')).read_text()
    assert len(list(cfg.parent.rglob('*-masklabel.png')))==16
    assert 'wooden table' not in ''.join(p.read_text() for p in cfg.parent.rglob('*.txt'))

def test_fixture_repeat(tmp_path):
    a=e.fixture(tmp_path/'a',e.HALF);b=e.fixture(tmp_path/'b',e.HALF)
    for f in a.parent.rglob('*.png'):assert f.read_bytes()==(b.parent/f.relative_to(a.parent)).read_bytes()

@pytest.fixture
def parser_stub(monkeypatch):
    # Execute the actual production parser definition without importing unavailable CUDA dependencies.
    m=types.ModuleType('fizgig.families.train');m.argparse=argparse;m.quant=types.SimpleNamespace(PRECISIONS=('bf16','int8','nf4'))
    tree=ast.parse((e.ROOT/'src/fizgig/families/train.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='setup_parser')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<production parser>','exec'),m.__dict__);monkeypatch.setitem(sys.modules,m.__name__,m);return m.setup_parser()

@pytest.mark.parametrize('b,lr,opt,epochs,resume,init',[(16,5e-5,'adamw',12,False,False),(16,1e-4,'adamw',12,True,False),(32,1e-4,'adamw',12,False,False),(16,1e-4,'muon',12,True,False),(16,5e-5,'adamw',4,False,True)])
def test_actual_command(tmp_path,parser_stub,b,lr,opt,epochs,resume,init):
    shapes=e.TWO if init else e.HALF;cfg=e.fixture(tmp_path/'dataset',shapes);out=tmp_path/'out';state=out/'probe-000001-state' if resume else None;weights=tmp_path/'init.safetensors' if init else None
    cmd=e.configure(e.c.build_command(tmp_path/'model',tmp_path/'vae',tmp_path/'te',cfg,out,shapes[0],'int8',40,optimizer=opt,ema=not init,resume=state,init=weights,epochs=epochs,block=b),lr,4,42)
    a=parser_stub.parse_args(cmd[2:]);assert a.network_type=='oftv2' and a.oftv2_block_size==b and a.learning_rate==lr and a.max_train_epochs==epochs
    assert a.optimizer_type==opt and a.precision=='int8' and a.blocks_to_swap==40 and a.oftv2_loader=='stream' and a.oftv2_attention=='auto' and not a.oftv2_deterministic
    assert a.gradient_accumulation_steps==4 and a.masked_training and a.mask_floor==.2 and a.save_state and a.save_state_on_train_end and a.keep_last_n_states==4
    assert a.save_every_n_epochs==4 and a.seed==42 and a.lr_scheduler=='constant' and a.lr_warmup_steps==0
    assert bool(a.oftv2_init_weights)==init and bool(a.resume)==resume

@pytest.mark.parametrize('b',[16,32])
def test_all_block_rotation_diagnostics(tmp_path,b):
    torch.set_num_threads(2);g=torch.Generator().manual_seed(42)
    # Full target inventory, smaller test projection dimensions for a bounded CPU test.
    path=tmp_path/'test.safetensors';t={k:torch.randn(3,b*(b-1)//2,generator=g)*.0001 for k in expected()};save_file(t,str(path));r=e.layer_stats(path,b);assert set(r)==set(t);assert all(0<v['generator']['max'] and v['orthogonality']['max']<1e-3 for v in r.values())
    t[next(iter(t))].fill_(2.0);save_file(t,str(path))
    with pytest.raises(RuntimeError,match='Rotation correctness'):e.layer_stats(path,b)

def test_contact_sheet(tmp_path):
    for v in ('base','adapter'):
        for s in (42,123):Image.new('RGB',(64,64),(10,20,30)).save(tmp_path/f'{v}__heldout__{s}.png')
    e.contact_sheet(tmp_path,['base','adapter'],['heldout'],[42,123]);assert Image.open(tmp_path/'sheet_heldout.png').size==(512,594)
