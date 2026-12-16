import itertools,json,sys
from pathlib import Path
import pytest
import torch
from fizgig.oftv2 import planner,hardware
from fizgig.oftv2.stream_probe import key_map,Reader
sys.path.insert(0,str(Path(__file__).parent))
import gate_portable as gp


def test_planner_grid():
    for card,fraction,mp,b in itertools.product((6,8,12,16,24,32,48),(.5,.75,.9,.95),(.25,.5,1,1.5,2,4),(8,16,32,64)):
        free=card*fraction
        for precision in ('auto','int8','bf16'):
            fits=planner.candidates(precision,-1,mp,b,free,card,native_bf16=True,int8_ok=True)
            if not fits:
                with pytest.raises(ValueError):planner.plan(precision,-1,mp,b,free,card)
                continue
            p,s,need,margin=fits[0];assert (p,s)==planner.plan(precision,-1,mp,b,free,card)[:2]
            assert need+margin<=free and 0<=s<=40 and (precision=='auto' or p==precision)


def test_capabilities_and_profiles():
    with pytest.raises(ValueError):planner.plan('auto',-1,1,16,24,24,native_bf16=False)
    with pytest.raises(ValueError):planner.plan('int8',36,1,16,8,8,int8_ok=False)
    assert planner.plan('auto',-1,1,16,24,24,int8_ok=False)[:2]==('bf16',0)
    rec=dict(precision='int8',swap=36,demand_gib=9.,seconds_per_step=1.)
    p,s,_=planner.plan('auto',-1,1,16,6.94,8,measured=[rec]);assert (p,s)!=('int8',36)
    rec['demand_gib']=.1;rec['seconds_per_step']=5
    r2=dict(precision='int8',swap=37,demand_gib=.1,seconds_per_step=4)
    assert planner.plan('auto',-1,1,16,6.94,8,measured=[rec,r2])[:2]==('int8',37)


def test_profile_match(tmp_path):
    p=tmp_path/'profile.json';h={'id':'gpu'};scope={'model':'base'};item=dict(precision='int8',swap=36,demand_gib=5.,seconds_per_step=2.,status='HEADROOM_PASS')
    d=dict(schema=1,fingerprint=h,groups=[dict(scope=scope,candidates=[item])]);p.write_text(json.dumps(d));assert len(hardware.load_measurements(p,h,scope)[0])==1
    assert hardware.load_measurements(p,{'id':'other'},scope)[0]==[]
    assert hardware.load_measurements(p,h,{'model':'other'})[0]==[]
    d['groups'][0]['candidates'].append(item);p.write_text(json.dumps(d));assert hardware.load_measurements(p,h,scope)[0]==[]


def test_select_gpu():
    rows=['GPU-aa-bb, 1024, 4096, 8192','GPU-cc-dd, 512, 10000, 12288']
    assert gp.select_row(rows,'aabb')['free_gib']==4
    assert gp.select_row(rows,'') is None
    assert gp.select_row(rows,'zz') is None
    assert gp.select_row(rows[:1],'')['used_gib']==1


def test_stream_fused(tmp_path):
    from safetensors.torch import save_file
    t=torch.arange(24,dtype=torch.bfloat16).reshape(6,4);p=tmp_path/'model.safetensors'
    prefix='layers.0.proj.';raw='diffusion_model.'+prefix+'qkv.weight';expected={prefix+x+'.weight':(2,4) for x in 'qkv'}
    save_file({raw:t,'rope.bands':torch.ones(2)},str(p))
    with Reader(p,expected) as r:
        assert set(r.keys())==set(expected)
        for i,x in enumerate('qkv'):torch.testing.assert_close(r.get_tensor(prefix+x+'.weight'),t.chunk(3)[i])
    hdr={raw:{'dtype':'BF16','shape':[6,4]}}
    assert len(key_map(hdr,expected))==3
    with pytest.raises(ValueError):key_map(hdr,{})
    with pytest.raises(ValueError):key_map({**hdr,prefix+'q.weight':{'dtype':'BF16','shape':[2,4]}},expected)
    with pytest.raises(ValueError):key_map({raw:{'dtype':'I8','shape':[6,4]}},expected)


def test_int8_oom_not_retried(monkeypatch):
    from fizgig.modules.int8_train import _Int8FrozenLinear
    def oom(*args):raise torch.OutOfMemoryError('CUDA out of memory')
    monkeypatch.setattr(torch,'_int_mm',oom)
    x=torch.ones((64,32),dtype=torch.bfloat16);w=torch.ones((32,32),dtype=torch.int8);scale=torch.ones((1,32))
    with pytest.raises(torch.OutOfMemoryError):_Int8FrozenLinear.apply(x,w,scale,None)
