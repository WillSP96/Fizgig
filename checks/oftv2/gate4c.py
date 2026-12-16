"""Gate 4C: real image caching, production training/resume/previews, one deterministic optimization candidate."""
from __future__ import annotations
import argparse,json,math,os,shutil,sys,time,traceback,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(HERE)]
# Child imports resolve both the source package and neighboring checks, not the root launcher.
os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT/'src'),str(HERE)))
os.environ['PYTHONSAFEPATH']='1'
import gate_perf as perf
import gate_compile as gc
import gate_portable as gp
from dynamics_common import require,compare_files,rotation_stats,file_bf16_hash,hash_summary
from fizgig.oftv2 import planner


def real_fixture(root,shapes):
    from PIL import Image,ImageDraw
    for folder,(w,h) in zip((root,root/'rectangle'),shapes):
        images=folder/'images';images.mkdir(parents=True);(folder/'cache').mkdir()
        for i in range(4):
            image=Image.new('RGB',(w,h),(45+i*30,80,125));d=ImageDraw.Draw(image)
            d.ellipse((w//5,h//5,w*4//5,h*4//5),fill=(210,150,50));d.rectangle((w//3,h//3,w*2//3,h*2//3),fill=(60,160,90))
            image.save(images/f'fixture{i:02}.png');(images/f'fixture{i:02}.txt').write_text('An orange circle and a green rectangle on a blue background',encoding='utf-8')
            mask=Image.new('L',(w,h),0);ImageDraw.Draw(mask).ellipse((w//5,h//5,w*4//5,h*4//5),fill=255);mask.save(images/f'fixture{i:02}-masklabel.png')
    cfg=root/'dataset.toml';cfg.write_text(gc.mixed_config_text(root,*shapes),encoding='utf-8');return cfg


class CacheResourceLimit(RuntimeError):
    """A safety guard or explicit OOM, not a mathematical correctness failure."""


def model_identity(path):
    st=path.stat()
    return {'path':str(path.resolve()),'size':st.st_size,'mtime_ns':st.st_mtime_ns}


def validate_fixture_cache(folder,shapes,stage):
    """Read all eight actual cache payloads; header or successful exit alone isn't sufficient."""
    import torch
    from safetensors import safe_open
    from fizgig.dataset.image_dataset import source_stamp
    records=[]
    for root,(w,h) in zip((folder,folder/'rectangle'),shapes):
        for i in range(4):
            stem=f'fixture{i:02}';image=root/'images'/f'{stem}.png'
            filename=(f'{stem}_{w:04d}x{h:04d}_mossimage.safetensors' if stage=='latents'
                      else f'{stem}_mossimage_te.safetensors')
            path=root/'cache'/filename
            with safe_open(str(path),framework='pt') as f:
                md=f.metadata() or {};require(md.get('architecture')=='mossimage','Wrong cache architecture: '+str(path))
                if stage=='latents':
                    key=f'latent_{h//16}x{w//16}'
                    require(set(f.keys())=={key} and md.get('width')==str(w) and md.get('height')==str(h)
                            and md.get('source')==source_stamp(image),'Wrong latent size/source: '+str(path))
                    x=f.get_tensor(key);require(tuple(x.shape)==(128,h//16,w//16) and x.dtype==torch.float32,'Wrong latent layout: '+str(path))
                else:
                    require(set(f.keys())=={'cond__hidden_states'} and md.get('caption1')==(root/'images'/f'{stem}.txt').read_text(encoding='utf-8'),'Wrong cached caption: '+str(path))
                    x=f.get_tensor('cond__hidden_states');require(x.ndim==2 and x.shape[1]==4096 and 0<x.shape[0]<=4096 and x.dtype==torch.bfloat16,'Wrong text cache layout: '+str(path))
                require(bool(torch.isfinite(x).all()),'Nonfinite cache tensor: '+str(path))
                records.append({'path':str(path),'shape':list(x.shape),'dtype':str(x.dtype)})
    return records


def reuse_validated_latents(report_path,folder,shapes,vae):
    """Copy only the previous completed main latent stage into the NEW workspace.

    Pre-R1 reports lack model identity: the caller must explicitly assert the same VAE
    by supplying --reuse-latents-from. Never reuse old text or training outputs.
    """
    previous=json.loads(report_path.read_text(encoding='utf-8-sig'))
    require(any(s.get('status')=='PASS' and Path(s.get('log','')).name=='cache_main_latents.txt'
                for s in previous.get('cache_stages',[])), 'Previous main latent stage not completed')
    old_identity=previous.get('models',{}).get('vae')
    require(old_identity is None or old_identity==model_identity(vae),'Previous VAE identity differs')
    old=Path(previous['workspace'])/'data_main'
    # The new generated fixtures must be identical. Compare image, mask AND caption contents.
    for root in (folder,folder/'rectangle'):
        source=old/root.relative_to(folder)
        expected={p.name for p in (root/'images').iterdir()}
        require(expected=={p.name for p in (source/'images').iterdir()},'Prior fixture files differ')
        for name in expected:
            require((root/'images'/name).read_bytes()==(source/'images'/name).read_bytes(),'Prior fixture content differs: '+name)
    records=validate_fixture_cache(old,shapes,'latents')
    # Preserve the old source timestamps so that source_stamp is still true after copying.
    for root in (folder,folder/'rectangle'):
        source=old/root.relative_to(folder)
        for p in (source/'images').iterdir():shutil.copy2(p,root/'images'/p.name)
    for record in records:
        path=Path(record['path']);shutil.copy2(path,folder/path.relative_to(old))
    copied=validate_fixture_cache(folder,shapes,'latents')
    return copied, ('recorded VAE identity matched' if old_identity else 'same VAE explicitly asserted by caller; legacy report lacks model identity')


def build_command(model,vae,te,cfg,out,shape,precision,swap,optimizer='adamw',ema=False,preview=False,attention='auto',strict=False,resume=None,init=None,loader='stream',epochs=2,block=16):
    from fizgig.families.moss_image import MOSS_IMAGE as d
    from fizgig.families import form,launch
    from fizgig.oftv2.gui import LABEL
    lr='1.0' if optimizer=='prodigy' else '5e-5'
    oa={'adamw':'eps=1e-6 weight_decay=0.01 betas=0.9,0.999','muon':'adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5','adafactor':'scale_parameter=False relative_step=False warmup_init=False weight_decay=0.01','prodigy':'d_coef=1.0 weight_decay=0.01'}.get(optimizer,'eps=1e-6 weight_decay=0.01')
    v={**form.DEFAULTS,'FAMILY_KIND':'standard','NETWORK_TYPE':LABEL,'OFTV2_BLOCK_SIZE':str(block),'OFTV2_INIT_WEIGHTS':str(init or ''),'OFTV2_LOADER':loader,'OFTV2_ATTENTION':attention,'OFTV2_DETERMINISTIC':strict,
       'RESUME_TRAINING':str(resume or ''),'LORA_NAME':'probe','LORA_OUTPUT_DIR':str(out),'MAX_TRAIN_EPOCHS':str(epochs),'SEED':str(perf.SEED),'LEARNING_RATE':lr,'LR_SCHEDULER':'constant','LR_WARMUP_STEPS':'0','OPTIMIZER_TYPE':optimizer,'OPTIMIZER_ARGS':oa,'GRADIENT_ACCUMULATION':'4','MAX_GRAD_NORM':'1.0','CAPTION_DROPOUT':'0','FAMILY_PRECISION':launch.PRECISION_LABELS[precision],'BLOCKS_SWAP':str(swap),'COMPILE_BLOCKS':'off','FAMILY_EMA':'0.98 (recommended)' if ema else 'Off','MASKED_TRAINING':True,'MASK_FLOOR':'0.2','DATASET_MEGAPIXELS':str(shape[0]*shape[1]/1e6),'SAVE_STATE':True,'SAVE_STATE_ON_TRAIN_END':True,'SAVE_EVERY_N_EPOCHS':'1','KEEP_LAST_N_STATES':'3','SAMPLE_ENABLED':preview,'SAMPLE_AT_FIRST':False,'SAMPLE_EVERY_N_EPOCHS':'1','SAMPLE_PROMPT':'A green rectangle inside an orange circle on a blue background','SAMPLE_WIDTH':'512','SAMPLE_HEIGHT':'512','SAMPLE_STEPS':'4','SAMPLE_CFG_SCALE':'1','SAMPLE_SEED':'42','SAMPLE_CHECKPOINT':False,'FAMILY_PREVIEW_LOOK':False,'FAMILY_TURBO_ON':False,'ENABLE_CACHE':False}
    models={f.pref_key:str({'dit':model,'vae':vae,'text_encoder':te}[f.role]) for f in d.model_files if f.role in ('dit','vae','text_encoder')}
    st=form.inputs(d,v,models=models,python=sys.executable,repo_dir=str(ROOT),image_folder=str(cfg.parent/'images'),cache_root=str(cfg.parent/'cache'),samples_dir=str(out/'sample'));st['DATASET_CONFIG']=str(cfg)
    plan=launch.LaunchPlan();cmd=launch.train_command(d,st,plan)
    for path,content in plan.files:
        f=Path(path);f.parent.mkdir(parents=True,exist_ok=True);f.write_text(content,encoding='utf-8')
    from fizgig.families.train import setup_parser
    a=setup_parser().parse_args(cmd[2:])
    require(a.network_type=='oftv2' and a.oftv2_loader==loader and a.oftv2_attention==attention and a.oftv2_deterministic==strict and a.optimizer_type==optimizer and a.precision==precision and a.blocks_to_swap==swap and a.masked_training and a.mask_floor==.2 and a.gradient_accumulation_steps==4 and a.max_train_epochs==epochs and a.oftv2_block_size==block,'Incorrect production GUI command')
    require(bool(a.sample_prompts)==preview and not (a.preview_checkpoint or a.preview_lora or a.speed_lora),'Incorrect preview options')
    return cmd


def verify(out,epoch,steps,optimizer,precision,swap,attention,strict,ema,block=16,loader='stream'):
    import torch
    from safetensors.torch import load_file
    from safetensors import safe_open
    from fizgig.oftv2.trainer import validate_optimizer_state
    path=out/f'probe-{epoch:06d}-state';meta=json.loads((path/'training_state.json').read_text(encoding='utf-8'));c=meta['oftv2'];s=c['settings'];updates=epoch*math.ceil(steps/4)
    cls={'adamw':'AdamW','adamw8bit':'AdamW8bit','muon':'BatchedMuon','adafactor':'Adafactor','prodigy':'Prodigy'}[optimizer]
    require(meta['epoch']==epoch and meta['global_step']==epoch*steps and meta['oftv2_scheduler']['last_epoch']==updates and meta['optimizer']==cls,'Invalid state counters/class')
    require(s['precision']==precision and s['swap']==swap and s['attention']==attention and s['deterministic']==strict and s['loader']==loader and s['optimizer']==optimizer and c['block_size']==block,'Invalid state settings')
    sd=torch.load(path/'optimizer.pt',map_location='cpu',weights_only=True);proxy=type(cls,(),{})();proxy.param_groups=[{**sd['param_groups'][0],'params':[torch.empty(shape,device='meta',dtype=torch.float32) for _,shape in c['parameters']]}];validate_optimizer_state(sd,proxy,updates)
    w=load_file(str(path/'lora.safetensors'));expected={k+'.oft_R.weight':tuple(sh) for k,sh in c['parameters']};require(set(w)==set(expected) and all(t.dtype==torch.float32 and tuple(t.shape)==expected[k] for k,t in w.items()),'Invalid raw layout');require((path/'rng.pt').is_file(),'Missing RNG state');require(len(w)==252 and sum(t.numel() for t in w.values())==planner.parameter_count(block) and all(torch.isfinite(t).all() for t in w.values()) and any(torch.count_nonzero(t) for t in w.values()),'Invalid adapter state')
    export=out/f'probe-{epoch:06d}.safetensors';raw=export.with_name(export.stem+'-raw.safetensors') if ema else export
    # The final numbered copy may not include a numbered raw export; use final raw only when present and final state matches.
    if ema and not raw.is_file():raw=out/'probe-raw.safetensors'
    with safe_open(str(raw),framework='pt') as f:require(set(f.keys())==set(w) and all(torch.equal(f.get_tensor(k),t) for k,t in w.items()),'Raw export/state mismatch')
    if ema:
        e=torch.load(path/'ema.pt',map_location='cpu',weights_only=True);require(e['n']==updates,'EMA count mismatch')
        with safe_open(str(export),framework='pt') as f:require(all(torch.equal(f.get_tensor(k+'.oft_R.weight'),t) for (k,_),t in zip(c['parameters'],e['shadow'])),'EMA export mismatch')
    else:require(not (path/'ema.pt').exists(),'Unexpected EMA state')
    stats=rotation_stats(w,block);require(stats['orthogonality_error']['max']<=1e-3 and stats['exact_cayley_error']['max']<=1e-3,'Rotation health failed')
    return dict(state=str(path),export=str(raw),ema_export=str(export) if ema else None,rotation=stats,updates=updates)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--vae',required=True,type=Path);p.add_argument('--text-encoder',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--timeout',type=int,default=2400);p.add_argument('--allow-marginal-2mp',action='store_true');p.add_argument('--reuse-latents-from',type=Path,help='Previous report JSON; supply only if using the identical VAE checkpoint');a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4c_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r={'schema':1,'status':'RUNNING','workspace':str(work),'trials':[],'skips':[],'cache_stages':[],'revision':'4C-R1'};fatal=False;resource_limited=False;canonical={}
    def flush():perf.write_json(rp,r)
    def skip(name,reason):r['skips'].append(dict(name=name,reason=reason));flush();print('SKIP '+name+': '+reason,flush=True)
    def run(cmd,log):
        if shutil.disk_usage(work).free/perf.GIB<2:raise CacheResourceLimit('Resource guard: under 2 GiB disk')
        ram=perf.ram_sample()
        if ram and ram['available_gib']<3:raise CacheResourceLimit('Resource guard: under 3 GiB free system RAM')
        result=perf.run_child(cmd,log,a.timeout)
        print(f"  {log.stem}: finished {result['status']} in {result['seconds']:.1f}s",flush=True)
        return result
    try:
        require(all(f.is_file() for f in (a.model,a.vae,a.text_encoder)) and a.timeout>0,'Need valid model files and timeout')
        if shutil.disk_usage(work).free/perf.GIB<16:raise CacheResourceLimit('Resource guard: need 16 GiB free disk at startup')
        os.environ.pop('FIZGIG_OFTV2_PROFILE',None);require(not os.environ.get('FIZGIG_SIM_VRAM_GB'),'Disable simulated VRAM')
        h=gp.probe();r['hardware']=h;hw=h['fingerprint'];require(hw['native_bf16'],'Native BF16 required');perf.gpu_sample=lambda:gp.selected_gpu(hw);card=hw['total_bytes']/perf.GIB;precision='int8' if h['int8_ok'] else 'bf16'
        model,vae,te=[f.resolve() for f in (a.model,a.vae,a.text_encoder)];r['models']={k:model_identity(p) for k,p in [('base',model),('vae',vae),('text_encoder',te)]};flush()
        def free():
            g=perf.gpu_sample();return min(h['free_gib'],g['free_gib']) if g else h['free_gib']
        def fit(shapes,prec=precision,attention='auto',strict=False,b=16):
            mp=max(w*h/1e6 for w,h in shapes);f=free()-planner.attention_reserve(mp,attention,strict)
            if f<=0:return None
            fits=planner.candidates(prec,-1,mp,b,f,card,native_bf16=True,int8_ok=h['int8_ok']);return fits[0][1] if fits else None
        def cache(name,shapes):
            cfg=real_fixture(work/('data_'+name),shapes)
            for stage,weight in [('latents',vae),('text',te)]:
                log=work/f'cache_{name}_{stage}.txt';start=time.monotonic()
                if name=='main' and stage=='latents' and a.reuse_latents_from:
                    try:
                        records,identity=reuse_validated_latents(a.reuse_latents_from,cfg.parent,shapes,vae)
                        log.write_text(f'Reused eight validated latent caches; {identity}\n',encoding='utf-8')
                        result=dict(name=name,stage=stage,status='PASS',reused=True,source=str(a.reuse_latents_from),vae_identity=identity,seconds=time.monotonic()-start,log=str(log),validated=records)
                        r['cache_stages'].append(result);flush();print(log.read_text().strip(),flush=True);continue
                    except Exception as e:
                        r['latent_reuse_rejected']=str(e);flush();print('Latent reuse rejected; recaching: '+str(e),flush=True)
                print(f'Starting {name} {stage} cache: {shapes}; detailed log {log}',flush=True)
                result=run([sys.executable,'-u',str(ROOT/'src/fizgig/families/cache.py'),'--family','moss_image','--stage',stage,'--dataset_config',str(cfg),'--model',str(weight)],log)
                result.update(name=name,stage=stage,reused=False);r['cache_stages'].append(result);flush()
                if result['status'] in ('RESOURCE_LIMIT','OOM'):
                    raise CacheResourceLimit(f'{name} {stage} cache: {result["status"]}: {result.get("reason", "explicit OOM")}')
                require(result['status']=='PASS',f'{name} {stage} cache failed: {log}')
                try:result['validated']=validate_fixture_cache(cfg.parent,shapes,stage)
                except Exception:
                    result['status']='FAIL_VALIDATION';flush();raise
                flush()
            from fizgig.dataset.config import BlueprintGenerator,ConfigSanitizer,generate_dataset_group_by_blueprint,load_user_config
            from fizgig.dataset.image_dataset import ImageDataset
            ImageDataset.loss_masks=True
            bp=BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(str(cfg)),argparse.Namespace(),architecture='mossimage');group=generate_dataset_group_by_blueprint(bp.dataset_group,training=True)
            require(group.num_train_items==8 and len(group)==8 and all(getattr(it,'mask_path',None) for ds in group.datasets for items in ds.batch_manager.buckets.values() for it in items),'Actual cache/mask preflight failed')
            require({tuple(k[-2:]) for ds in group.datasets for k in ds.batch_manager.bucket_resos}==set(shapes),'Actual cache shapes differ')
            return cfg
        def trial(name,cfg,shapes,swap,prec=precision,opt='adamw',ema=False,preview=False,attention='auto',strict=False,pause=False,init=None,trace=False,epochs=2,fail_preview=False,block=16,loader='stream'):
            nonlocal fatal,resource_limited
            out=work/name;out.mkdir();t=dict(name=name,status='RUNNING',runs=[],metrics=[],observations=[],precision=prec,swap=swap,attention=attention,strict=strict);r['trials'].append(t);flush()
            try:
                if pause:(out/'.pause_requested').touch()
                resume=None
                for part in ('initial','resume') if pause else ('initial',):
                    obs=out/part;cmd=build_command(model,vae,te,cfg,out,shapes[0],prec,swap,opt,ema,preview,attention,strict,resume,init,loader,epochs,block)
                    flags=(['--trace'] if trace else [])+(['--fail-preview'] if fail_preview else [])
                    child=[sys.executable,'-u',str(HERE/'gate4c_probe.py'),'--obs',str(obs),*flags,'--',*cmd[2:]]
                    result=run(child,out/(part+'_console.txt'));t['runs'].append(result);m=perf.memory_metrics(result);t['metrics'].append(m)
                    ob=json.loads((obs/'production.json').read_text(encoding='utf-8')) if (obs/'production.json').is_file() else {};t['observations'].append(ob);flush()
                    log=Path(result['log']).read_text(encoding='utf-8',errors='replace')
                    if fail_preview:
                        require(result['status']!='PASS' and 'Injected Gate 4C preview OOM' in log and ob.get('previews') and ob['previews'][-1]['raw_match'] and ob['previews'][-1]['frozen_match'] and ob['previews'][-1]['optimizer_match'] and ob['previews'][-1]['ema_match'] and ob['previews'][-1]['training_mode_match'],'Injected preview OOM did not stop safely')
                        t['final']=verify(out,1,8,opt,prec,swap,attention,strict,ema,block,loader);t['status']='PASS_EXPECTED_STOP';return t
                    if result['status']!='PASS':
                        if result['status']=='RESOURCE_LIMIT':fatal=True;resource_limited=True
                        t['status']=result['status'];t['failure_tail']=log[-5000:];return t
                    require('PASS_GATE4C_PRODUCTION_CHILD' in log and (loader!='stream' or '[OFTv2] production streaming load completed' in log),'Actual production child/loader unverified')
                    tr=json.loads((obs/'trace.json').read_text(encoding='utf-8'));require(tr['base_after']['match'],'Frozen base mutation');t.setdefault('base_hashes',[]).append(tr['base']['sha256'])
                    if prec not in canonical:
                        canonical[prec]=hash_summary(file_bf16_hash(model))['sha256'] if prec=='bf16' else tr['base']['sha256']
                    require(tr['base']['sha256']==canonical[prec],'Frozen base mutation or mismatch against canonical source')
                    require(ob['mask_calls']==8*(1 if pause else epochs),'Incorrect masked microbatch count')
                    require(len(m['epochs'])==len(m['epoch_memory'])==(1 if pause else epochs),'Missing epoch telemetry')
                    if len(t['base_hashes'])>1:require(len(set(t['base_hashes']))==1,'Frozen base mutation across resume')
                    if init and part=='initial':require(ob.get('initialized_weights'),'Weight-only initialization not verified')
                    require(not preview or (ob['previews'] and all(p['images']>0 and all(p[k] for k in ('raw_match','frozen_match','optimizer_match','ema_match','training_mode_match','render_weights_match')) for p in ob['previews'])),'Preview integrity missing')
                    require(prec!='int8' or all(e.get('int8_fallback_calls',-1)==0 for e in m['epoch_memory']),'INT8 fallback')
                    if part=='resume':require(ob['restored_raw'] and ob['restored_optimizer'],'Resume restoration hooks missing')
                    if pause and part=='initial':
                        t['paused']=verify(out,1,8,opt,prec,swap,attention,strict,ema,block,loader);resume=t['paused']['state'];(out/'.pause_requested').unlink(missing_ok=True)
                t['final']=verify(out,epochs,8,opt,prec,swap,attention,strict,ema,block,loader);t['status']='PASS';return t
            except CacheResourceLimit:
                resource_limited=True;fatal=True;t['status']='RESOURCE_LIMIT';t['traceback']=traceback.format_exc();return t
            except Exception:
                t['status']='FAIL';t['traceback']=traceback.format_exc();return t
            finally:
                if t['status'] not in ('PASS','PASS_EXPECTED_STOP') and any(k in (t.get('traceback','')+t.get('failure_tail','')).lower() for k in ('frozen base mutation','frozen base or quantization scales changed','device-side assert','illegal memory','internal assert','preview state changed','resource guard')):fatal=True
                flush();print(name+': '+t['status'],flush=True)
        def passed(t):return t and t['status']=='PASS'
        # Actual encoders for two native bucket sizes, not injected latent tensors.
        quarter=((512,512),(384,640));half=((704,704),(512,960));one=((1024,1024),(768,1344));two=((1408,1408),(1024,1920));higher=((1216,1216),(896,1664))
        primary=one if fit(one) is not None else half if fit(half) is not None else quarter
        ps=fit(primary)
        if ps is None:raise CacheResourceLimit('No conservative fit for actual cache training')
        cfg=cache('main',primary)
        main=trial('actual_cache_preview_resume',cfg,primary,ps,ema=True,preview=True,pause=True)
        if not passed(main) and not fatal:
            main=trial('actual_cache_no_preview_control',cfg,primary,ps,ema=True,pause=True)
        if resource_limited:raise CacheResourceLimit('Resource limit in primary training trial')
        require(not fatal,'Fatal correctness failure in primary trial')
        # Same-base frozen hashes and exact moments after restoration checked above.
        small=cache('quarter',quarter) if primary!=quarter else cfg;ss=fit(quarter)
        if ss is None:raise CacheResourceLimit('No quarter-MP fit')
        for opt in ('muon','adafactor','prodigy','adamw8bit'):
            if fatal:break
            trial('production_'+opt,small,quarter,ss,opt=opt,pause=True)
        bs=fit(quarter,'bf16')
        if not fatal and bs is not None:trial('bf16_stream_resume',small,quarter,bs,prec='bf16',pause=True)
        else:skip('bf16_stream_resume','No conservative BF16 fit or fatal prior failure')
        if not fatal:trial('preview_injected_oom',small,quarter,ss,ema=True,preview=True,fail_preview=True)
        # ONE candidate for deterministic overhead: strict native Flash SDPA. Controls are not candidate optimizations.
        if not fatal:
            shape=next((sh for sh in (one,half,quarter) if fit(sh,attention='math',strict=True) is not None),None)
            if shape is None:
                skip('deterministic_flash','No conservative strict math comparison fit');r['deterministic_experiment']={'decision':'DEFER_FURTHER_WORK','reason':'No safe comparison fit'}
            else:
                dcfg=cfg if shape==primary else small if shape==quarter else cache('deterministic',shape);ds=fit(shape,attention='math',strict=True)
                base=trial('det_auto_reference',dcfg,shape,ds,trace=True)
                ma=trial('det_math_a',dcfg,shape,ds,attention='math',strict=True,trace=True) if not fatal else None
                mb=trial('det_math_b',dcfg,shape,ds,attention='math',strict=True,trace=True) if passed(ma) else None
                def exact(x,y):
                    if not passed(x) or not passed(y):return False
                    return compare_files(x['final']['export'],y['final']['export'])['exact'] and compare_files(work/x['name']/'initial'/'backward_04.safetensors',work/y['name']/'initial'/'backward_04.safetensors')['exact'] and x['base_hashes']==y['base_hashes'] and json.loads((work/x['name']/'initial'/'trace.json').read_text())['inputs']==json.loads((work/y['name']/'initial'/'trace.json').read_text())['inputs']
                math_exact=exact(ma,mb);fa=fb=None
                if math_exact and passed(base) and not fatal:
                    fa=trial('det_flash_a',dcfg,shape,ds,attention='flash',strict=True,trace=True)
                    if passed(fa) and not fatal:fb=trial('det_flash_b',dcfg,shape,ds,attention='flash',strict=True,trace=True)
                result={'candidate':'strict native PyTorch Flash Attention','shape':shape,'math_exact':math_exact,'flash_exact':exact(fa,fb),'decision':'DEFER_FURTHER_WORK'}
                if all(passed(t) for t in (base,ma,mb,fa,fb)):
                    def speed(t):return t['metrics'][0]['epochs'][-1]['seconds_per_microbatch']
                    def vram(t):return t['metrics'][0]['peak_reserved_gib']
                    math_s=(speed(ma)+speed(mb))/2;flash_s=(speed(fa)+speed(fb))/2;auto_s=speed(base)
                    parity=compare_files(work/ma['name']/'initial'/'backward_04.safetensors',work/fa['name']/'initial'/'backward_04.safetensors')
                    headroom=[s['gpu']['free_gib'] for t in (fa,fb) for run in t['runs'] for s in run['samples'] if s['gpu']]
                    result.update(math_seconds=math_s,flash_seconds=flash_s,auto_seconds=auto_s,math_reserved=max(vram(ma),vram(mb)),flash_reserved=max(vram(fa),vram(fb)),gradient_parity=parity,flash_min_free=min(headroom) if headroom else None)
                    if math_exact and result['flash_exact'] and flash_s<=.90*math_s and flash_s<=1.10*auto_s and result['flash_reserved']<=result['math_reserved'] and parity['cosine']>=.999 and parity['relative_l2']<=.03 and headroom and min(headroom)>=.35:
                        result['decision']='CANDIDATE_PASSES_REVIEW'
                r['deterministic_experiment']=result;flush()
        if not fatal:
            bs64=fit(quarter,b=64)
            if bs64 is not None:trial('block64_quarter',small,quarter,bs64,block=64)
            else:skip('block64_quarter','No conservative fit')
        # New resolution uses genuinely re-encoded latents; no cached latent reuse from main.
        target=two;ts=fit(target)
        if ts is None and a.allow_marginal_2mp and precision=='int8' and card>=7.5 and free()>=6.85:ts=40
        if ts is None:
            skip('2mp_continuation','No conservative fit; use --allow-marginal-2mp only with measured headroom')
            target=higher if primary!=higher else one;ts=fit(target)
        if not fatal and passed(main) and ts is not None and target!=primary:
            highcfg=cache('higher',target);trial('fresh_resolution_continuation',highcfg,target,ts,init=main['final']['ema_export'],epochs=1)
        else:skip('fresh_resolution_continuation','No distinct fitting resolution or fatal prior failure')
        r['status']='PARTIAL_RESOURCE_LIMIT' if resource_limited else 'PASS_GATE4C_MEASUREMENTS' if not fatal else 'BLOCKED_CORRECTNESS'
        r['qualification_complete']=all(t['status'] in ('PASS','PASS_EXPECTED_STOP') for t in r['trials'] if not t['name'].startswith('det_')) and not r['skips']
        required={'actual_cache_preview_resume','preview_injected_oom'}
        if not fatal and not required.issubset({t['name'] for t in r['trials'] if t['status'] in ('PASS','PASS_EXPECTED_STOP')}):r['status']='PARTIAL_QUALIFICATION'
    except CacheResourceLimit:
        r['status']='PARTIAL_RESOURCE_LIMIT';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    except Exception:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    finally:
        flush();z=rp.with_suffix('.zip')
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.write(rp,rp.name)
            for f in work.rglob('*'):
                if f.is_file() and (f.name.endswith('_console.txt') or (f.parent==work and f.name.startswith('cache_') and f.suffix=='.txt') or f.name in ('trace.json','production.json')):archive.write(f,str(f.relative_to(work)))
        print(r['status']+'; report: '+str(z),flush=True)
    return 0 if r['status']=='PASS_GATE4C_MEASUREMENTS' else 1

if __name__=='__main__':raise SystemExit(main())
