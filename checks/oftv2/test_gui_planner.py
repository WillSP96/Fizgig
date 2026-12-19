import json
import pytest
from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.oftv2 import gui, planner


def vals(**kw):
    return {**form.DEFAULTS, 'NETWORK_TYPE': gui.LABEL, 'LORA_NAME':'test', 'DATASET_MEGAPIXELS':'1.0',
            'FAMILY_KIND':'standard', 'LEARNING_RATE':'5e-5', **kw}


def inputs(tmp, **kw):
    d=get('moss_image')
    s=form.inputs(d, vals(**kw), models={}, python='python', repo_dir='.', image_folder=str(tmp),
                  cache_root=str(tmp/'cache'), samples_dir=str(tmp/'sample'), send_only_swap=True)
    s.update(DATASET_CONFIG=str(tmp/'ds.toml'),LORA_OUTPUT_DIR=str(tmp/'out'))
    return d,s


def test_planner_and_parameters():
    assert [planner.parameter_count(b) for b in (8,16,32,64)] == [3462144,7418880,15332352,31159296]
    assert planner.plan('auto', -1, 1.048576, 16, 6.94, 8)[:2]==('int8',36)
    assert planner.plan('auto', -1, 1.982464, 16, 8, 8)[:2]==('int8',40)
    assert planner.plan('auto',-1,1.048576,16,24,24)[:2]==('bf16',0)
    assert planner.plan('bf16',12,1,16,3,8)[:2]==('bf16',12)
    assert planner.estimate('int8',36,1,64)>planner.estimate('int8',36,1,16)
    assert planner.estimate('int8',36,1,16)>planner.estimate('int8',40,1,16)
    for p,s,mp,bs,free in [('nf4',0,1,16,8),('auto',41,1,16,8),('auto',-1,2,16,4),('auto',-1,1,3,8),('auto',-1,1,16,0)]:
        with pytest.raises(ValueError):planner.plan(p,s,mp,bs,free,8)


def test_resume_pins_plan(tmp_path):
    (tmp_path/'training_state.json').write_text(json.dumps({'oftv2':{'settings':{'precision':'int8','swap':36}}}))
    assert planner.plan('auto',-1,1,16,2,8,tmp_path)[:2]==('int8',36)
    with pytest.raises(ValueError):planner.plan('auto',40,1,16,8,8,tmp_path)
    with pytest.raises(ValueError):planner.plan('bf16',-1,1,16,8,8,tmp_path)


def test_form_is_moss_only():
    for family in ('moss_image','klein','acestep15xl'):
        d=get(family)
        rows={r['key']:r for s in form.form(d)['sections'] for r in s['rows']}
        assert ('OFTV2_BLOCK_SIZE' in rows)==(family=='moss_image')
        assert (gui.LABEL in rows.get('NETWORK_TYPE',{}).get('choices',[]))==(family=='moss_image')
    d=get('moss_image')
    v=vals(ADAPTIVE_LR=True, OPTIMIZER_TYPE='muon', FAMILY_PRECISION=launch.PRECISION_LABELS['nf4'], BATCH_SIZE='3', SAMPLE_ENABLED=True, MASKED_TRAINING=True)
    s=form.state(d,v)
    assert {'NETWORK_DIM','NETWORK_ALPHA','LOKR_FACTOR'}<=set(s['hidden'])
    assert 'OFTV2_BLOCK_SIZE' not in s['hidden'] and 'LEARNING_RATE' not in s['hidden']
    assert s['force']['ADAPTIVE_LR'] is False and s['force'].get('SAMPLE_ENABLED') is None
    assert s['force'].get('OPTIMIZER_TYPE') is None and s['force']['BATCH_SIZE']=='1'
    assert 'FAMILY_PRECISION' not in s['force']
    assert launch.PRECISION_LABELS['nf4'] in s['disabled_choices']['FAMILY_PRECISION']
    assert 'MASKED_TRAINING' not in s['force']
    lora=form.state(d,vals(NETWORK_TYPE='LoRA (standard)'))
    assert 'OFTV2_BLOCK_SIZE' in lora['hidden'] and 'NETWORK_DIM' not in lora['hidden']
    lokr=form.state(d,vals(NETWORK_TYPE='LoKR (Kronecker)'))
    assert 'OFTV2_BLOCK_SIZE' in lokr['hidden'] and 'LOKR_FACTOR' not in lokr['hidden']


def test_launch_command_and_preset(tmp_path):
    p=tmp_path/'weights.safetensors';p.touch()
    d,s=inputs(tmp_path,OFTV2_BLOCK_SIZE='32',OFTV2_INIT_WEIGHTS=str(p),MASKED_TRAINING=True,MASK_FLOOR='0.2',
               BATCH_SIZE='4',SAMPLE_ENABLED=True,ADAPTIVE_LR=True,OPTIMIZER_TYPE='muon',STAGE_MP='0.25',FAMILY_DOP=True,
               FAMILY_REG_ON=False,MULTI_CAPTION=True,TRAINING_MAPS=True,FACE_BOOST=True)
    cmd=launch.train_command(d,s,launch.LaunchPlan())
    for k,v in [('--network_type','oftv2'),('--oftv2_block_size','32'),('--oftv2_init_weights',str(p)),('--precision','auto'),('--blocks_to_swap','-1'),('--optimizer_type','muon'),('--compile_blocks','off')]:
        assert cmd[cmd.index(k)+1]==v
    assert '--dop' in cmd and cmd[cmd.index('--dop_every')+1]=='2'
    for k in ('--adaptive_lr','--training_maps','--send_only_swap','--stage_dataset_config','--multi_caption','--face_weight','--mask_prior','--reg_per_epoch'):
        assert k not in cmd
    assert s['MASKED_TRAINING'] and s['MASK_FLOOR']=='0.2'
    assert launch.batch_size(d,s)==1 and launch.stage_mp(d,s)==0
    preset=form.to_preset(d,vals(OFTV2_BLOCK_SIZE='32',OFTV2_INIT_WEIGHTS=str(p)))
    assert 'OFTV2_INIT_WEIGHTS' not in preset
    assert form.apply_preset(d,{},preset)['OFTV2_BLOCK_SIZE']=='32'
    for label in ('LoRA (standard)','LoKR (Kronecker)'):
        _,other=inputs(tmp_path,NETWORK_TYPE=label,OFTV2_BLOCK_SIZE='64',OFTV2_INIT_WEIGHTS=str(p))
        c=launch.train_command(d,other,launch.LaunchPlan())
        assert not any(k.startswith('--oftv2') for k in c)


def test_bad_block_size(tmp_path):
    with pytest.raises(ValueError):gui.block_size({'OFTV2_BLOCK_SIZE':'15'})


def test_live_plan_request():
    from fizgig.web import batch_plan
    d=get('moss_image')
    req=batch_plan.request(d,vals())
    assert req[:2]==('auto',-1) and req[3]==1 and 0.9<=req[2]<=1.1
    assert batch_plan.run_for(d,vals(OFTV2_BLOCK_SIZE='32'),{})=={'network_type':'oftv2','block_size':32,'attention':'auto','deterministic':False}
    assert batch_plan.request(d,vals(NETWORK_TYPE='LoRA (standard)',BATCH_SIZE='1')) is None
