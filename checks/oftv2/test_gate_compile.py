import sys
from pathlib import Path
import pytest
import torch
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).parent))
import compile_probe
import gate_compile
from fizgig.oftv2 import planner
from fizgig.oftv2.rotation import OFTv2Rotation


def test_calibrated_policy():
    for mp in (.984,1.048576):
        p,s,msg=planner.plan('auto',-1,mp,16,6.94,8)
        assert (p,s)==('int8',36) and 'mixed-bucket' in msg
    for mp in (1.96608,1.982464,2.):
        with pytest.raises(ValueError):planner.plan('auto',-1,mp,16,6.94,8)
    assert planner.plan('auto',-1,1.982464,16,8,8)[:2]==('int8',40)
    for precision,mp,b,free in [('auto',1.982464,16,6.7),('auto',2.01,16,6.94),('auto',1.982464,32,6.94),('bf16',1.982464,16,6.94)]:
        with pytest.raises(ValueError):planner.plan(precision,-1,mp,b,free,8)
    assert planner.plan('int8',40,2.,16,4,8)[:2]==('int8',40)


@pytest.mark.parametrize('b',[8,16,32,64])
def test_polynomial_exact_match(b):
    m=OFTv2Rotation(b*3,b)
    with torch.no_grad():m.weight.normal_(0,.01)
    assert torch.equal(compile_probe.polynomial(m.weight,m._indices,b),m.rotation())
    g1=torch.autograd.grad(compile_probe.polynomial(m.weight,m._indices,b).square().sum(),m.weight)[0]
    g2=torch.autograd.grad(m.rotation().square().sum(),m.weight)[0]
    torch.testing.assert_close(g1,g2,rtol=0,atol=0)


def test_compiled_checkpoint_gradients():
    m=OFTv2Rotation(64,16);x=torch.randn(1,8,64,requires_grad=True)
    target=torch.randn_like(x)
    def run():
        y=checkpoint(m,x,use_reentrant=False);return y,torch.autograd.grad((y*target).mean(),(m.weight,x))
    y,g=run();original,counts=compile_probe.install('aot_eager')
    try:
        yy,gg=run();torch.testing.assert_close(yy,y)
        for a,b in zip(gg,g):torch.testing.assert_close(a,b)
        assert counts['graphs']>=1
        with torch.no_grad():torch.testing.assert_close(m.rotation(),original(m))
    finally: OFTv2Rotation.rotation=original;torch._dynamo.reset()


def test_command_wrapper():
    cmd=['python','-u','trainer.py','--precision','int8','--blocks_to_swap','36','--compile_blocks','off']
    a=gate_compile.auto_command(cmd);assert a[-1]=='off' and a[a.index('--blocks_to_swap')+1]=='-1' and a[a.index('--precision')+1]=='auto'
    c=gate_compile.compile_command(cmd);assert c[:2]==cmd[:2] and c[3:]==['--train-script','trainer.py','--',*cmd[3:]]


def test_mixed_config(tmp_path):
    import tomllib
    root=tmp_path/'mixed'
    d=tomllib.loads(gate_compile.mixed_config_text(root,(1024,1024),(768,1344)))
    assert d['general']['batch_size']==1 and d['general']['enable_bucket'] is False
    assert [x['resolution'] for x in d['datasets']]==[[1024,1024],[768,1344]]
    assert len({x['cache_directory'] for x in d['datasets']})==2
    assert len({x['item_prefix'] for x in d['datasets']})==2
