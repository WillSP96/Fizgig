import copy, os, types
import pytest
import torch
from fizgig.oftv2 import gui, planner, trainer
from fizgig.families import form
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

def test_network_parser_defaults():
    from fizgig.families.train import setup_parser

    parser = setup_parser()
    args = ["--family", "moss_image", "--dit", "model", "--output_dir", "out", "--output_name", "adapter"]
    assert parser.parse_args(args).network_type == "lora"
    assert parser.parse_args(args + ["--network_type", "oftv2"]).network_type == "oftv2"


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
    # Earlier optimizer steps may have initialized CUDA even with CPU tensors.
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    fake=types.ModuleType('fizgig.moss_image.model');fake.sdpa_kernel=lambda *a,**k:None;original=fake.sdpa_kernel
    from fizgig import moss_image
    monkeypatch.setattr(moss_image,'model',fake,raising=False)
    before=torch.are_deterministic_algorithms_enabled();old=os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    with pytest.raises(RuntimeError,match='test'):
        with execution('math',True):
            assert torch.are_deterministic_algorithms_enabled() and fake.sdpa_kernel is not original
            raise RuntimeError('test')
    assert torch.are_deterministic_algorithms_enabled()==before and fake.sdpa_kernel is original and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==old

def test_strict_mode_rejects_late_configuration(monkeypatch):
    from fizgig.oftv2.numerics import execution

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before CUDA initialization"):
        with execution("math", True):
            pytest.fail("Strict mode should reject late configuration")
