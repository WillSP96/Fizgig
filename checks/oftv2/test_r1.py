from pathlib import Path
import sys
import torch
import pytest
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).parent))
from r1_checks import rotation_oracle, first_update, epsilon_replay, behavior, gradient_screen, attention_probe, linear_probe
from dynamics_common import compare_tensors
from gate_dynamics_r1 import child_command

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('b',[8,16,32,64])
def test_rotation_reference(dtype,b):
    r=rotation_oracle('cpu',dtype,b);assert r['repeat']['exact'] and r['checkpoint']['relative_l2']<.001


def test_adamw_reference_and_eps(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';a.mkdir();b.mkdir()
    raw={'x':torch.tensor([[.7,.2,1e-7,-1e-7],[.9,-.8,-1e-7,1e-7]])};other={'x':raw['x'].clone()};other['x'][0,2]=-1e-7
    for folder,g in ((a,raw),(b,other)):
        p=torch.nn.Parameter(torch.zeros_like(g['x']));o=torch.optim.AdamW([p],lr=5e-5,eps=1e-8);p.grad=g['x'].clone();torch.nn.utils.clip_grad_norm_([p],1.);save_file(g,str(folder/'backward_04.safetensors'));save_file({'x':p.grad},str(folder/'first_postclip_gradient.safetensors'));o.step();save_file({'x':p.detach()},str(folder/'first_updated_weights.safetensors'))
        assert first_update(folder)['pass_reference']
    rows=epsilon_replay(a,b);assert len(rows)==4 and rows[-1]['relative_l2']<rows[0]['relative_l2']
    save_file({'x':torch.ones_like(raw['x'])},str(a/'first_updated_weights.safetensors'));assert not first_update(a)['pass_reference']


def test_behavior_and_gradient_screen():
    def t(loss,d):return {'loss':[{'l':v} for v in loss],'final':{'rotation':{'rotation_displacement':{'median':d}}}}
    assert behavior(t([1.,2.],.1),t([1.04,1.98],.105))['screen_pass']
    assert not behavior(t([1.,2.],.1),t([1.,2.],.3))['screen_pass']
    m=compare_tensors({'x':torch.ones(3)},{'x':torch.ones(3)})
    tr={'inputs':[dict(match=True,loss_a=1.,loss_b=1.)]*4,'snapshots':{k:m for k in ['backward_01','backward_02','backward_03','backward_04','first_postclip_gradient']}}
    # No final-weight similarity criterion.
    assert gradient_screen(tr);tr['inputs'][0]['match']=False;assert not gradient_screen(tr)


def test_math_attention_cpu():
    assert attention_probe('cpu','MATH')['reference_pass']


def test_weight_only_cpu():
    assert linear_probe('cpu',True)['repeat']['exact']


def test_child_command_path():
    cmd=child_command(['python','-u','train.py','--network_type','oftv2'],'out','stream',False,True,True)
    assert Path(cmd[2]).name=='r1_probe.py' and '--trace' in cmd and '--hash-base' in cmd and cmd[-2:]==['--network_type','oftv2']


def test_resume_state_fingerprints():
    from r1_probe import state_fingerprints
    import copy
    p=torch.nn.Parameter(torch.zeros(4,28));o=torch.optim.AdamW([p],lr=5e-5);p.grad=torch.ones_like(p);o.step();sd=copy.deepcopy(o.state_dict())
    q=torch.nn.Parameter(p.detach().clone());new=torch.optim.AdamW([q],lr=5e-5);new.load_state_dict(sd)
    expected=state_fingerprints(sd);assert expected==state_fingerprints(new.state_dict())
    new.state[q]['exp_avg'][0,0]+=1;assert expected!=state_fingerprints(new.state_dict())
    # Normalized nested 8-bit checkpoint representation and flat version compare equally.
    entry={'step':2,'state1':torch.ones(4,dtype=torch.uint8),'state2':torch.zeros(4,dtype=torch.uint8),'qmap1':torch.ones(256),'qmap2':torch.ones(256)}
    a={'param_groups':[{'params':[0]}],'state':{0:entry}}
    b={'param_groups':[{'params':[0]}],'state':{0:{'step':torch.tensor(2.),'__bnb_optimizer_quant_state__':{k:v for k,v in entry.items() if k!='step'}}}}
    assert state_fingerprints(a)==state_fingerprints(b)
