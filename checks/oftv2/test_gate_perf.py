"""CPU-only preflight for the next GPU harness."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import torch
import pytest

spec=importlib.util.spec_from_file_location('gate_perf',Path(__file__).with_name('gate_perf.py'))
perf=importlib.util.module_from_spec(spec); spec.loader.exec_module(perf)


@pytest.mark.parametrize('w,h',[(512,512),(1024,1024),(1408,1408),(768,1344),(1024,1920)])
def test_fixture_and_actual_cli(tmp_path,w,h):
    pytest.importorskip("toml")
    pytest.importorskip("voluptuous")
    pytest.importorskip("accelerate")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    cfg=perf.fixture(tmp_path/'fixture',w,h,1)
    from safetensors.torch import load_file
    caches=list((cfg.parent/'cache').glob(f'*_{w:04d}x{h:04d}_*.safetensors'))
    assert len(caches)==1
    data=load_file(str(caches[0])); assert next(iter(data.values())).shape==(128,h//16,w//16)
    cmd=perf.command(tmp_path/'base.safetensors',cfg,tmp_path/'out',36,w,h,optimizer='adamw8bit',eps=1e-6,ema=True)
    assert cmd[cmd.index('--optimizer_args')+1]=='eps=1e-06 betas=0.9,0.999 weight_decay=0.01'


def test_rotation_statistics():
    z=perf.rotation_statistics({'a':torch.zeros(3,120),'b':torch.zeros(5,120)})
    assert all(v=={'median':0.,'p95':0.,'max':0.,'count':8} for v in z.values())
    t=torch.full((8,120),.001)
    d=perf.rotation_statistics({'a':t})
    assert d['generator_frobenius']['max']==pytest.approx((240*1e-6)**.5)
    assert d['orthogonality_error']['max']<1e-5
    with pytest.raises(RuntimeError): perf.rotation_statistics({'a':torch.full((1,120),float('nan'))})


def test_log_metrics_and_guard(tmp_path):
    log=tmp_path/'log.txt'; g=perf.GIB
    log.write_text('INFO:__main__:epoch 1/2  avr_loss=1.2345  step=4  5.21s/step  lr=5.000e-05\n'
                   'INFO:__main__:[OFTv2] epoch memory: '+json.dumps({'epoch':1,'peak_allocated_bytes':3*g,'peak_reserved_bytes':4*g,'device_used_at_epoch_end_bytes':5*g,'device_total_bytes':8*g})+'\n')
    r={'log':str(log),'samples':[{'gpu':{'used_gib':5},'ram':{'available_gib':8,'process_tree_rss_gib':10}}]}
    m=perf.memory_metrics(r)
    assert m['peak_allocated_gib']==3 and m['peak_reserved_gib']==4 and m['epochs'][0]['seconds_per_microbatch']==5.21
    assert perf.may_continue(m,{'free_gib':6.94,'total_gib':8})[0]
    assert not perf.may_continue(m,None)[0]
    assert not perf.may_continue({**m,'peak_reserved_gib':6.5},{'free_gib':6.94,'total_gib':8})[0]


def test_child_exit_and_timeout(tmp_path,monkeypatch):
    monkeypatch.setattr(perf,'gpu_sample',lambda:None); monkeypatch.setattr(perf,'ram_sample',lambda pid=None:None)
    r=perf.run_child([sys.executable,'-c','print("hello")'],tmp_path/'ok.txt',10)
    assert r['status']=='PASS'
    r=perf.run_child([sys.executable,'-c','raise RuntimeError("CUDA out of memory")'],tmp_path/'oom.txt',10)
    assert r['status']=='OOM'
    r=perf.run_child([sys.executable,'-c','raise ValueError("bad state")'],tmp_path/'fail.txt',10)
    assert r['status']=='FAIL'
    with pytest.raises(TimeoutError): perf.run_child([sys.executable,'-c','import time;time.sleep(60)'],tmp_path/'timeout.txt',1)


def test_command_real_parser_definition_without_trainer_dependencies(tmp_path):
    # Execute ONLY the actual parser definition; full trainer imports require optional GPU environment packages.
    from fizgig.families import quant
    tree=ast.parse((perf.ROOT/'src/fizgig/families/train.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='setup_parser')
    ns={'argparse':argparse,'quant':quant}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual setup_parser>','exec'),ns)
    for optimizer in ('adamw','adamw8bit'):
        for ema in (False,True):
            cmd=perf.command(tmp_path/'base.safetensors',tmp_path/'ds'/'dataset.toml',tmp_path/'out',36,1024,1024,
                             optimizer=optimizer,eps=1e-6,ema=ema,parser=ns['setup_parser']())
            assert cmd[cmd.index('--optimizer_args')+1]=='eps=1e-06 betas=0.9,0.999 weight_decay=0.01'
