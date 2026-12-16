"""Gate 4B1: isolated, eager full-trainer performance and matched optimizer qualification.
Synthetic inputs only. Nothing modifies real datasets/models or Auto policy. Each trial has
its own output directory; failure stops the sweep unless an exploratory resource limit is hit.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
GIB = 2**30
SEED = 42
EPOCHS = 2
PARAMETERS = 7418880
MARGIN = .65


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def gpu_sample():
    """Device-wide NVIDIA memory, if available on this single-GPU system. Not PyTorch peak."""
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total',
                                       '--format=csv,noheader,nounits'], text=True, timeout=5,
                                      stderr=subprocess.DEVNULL).strip().splitlines()
        if len(out) != 1:
            return None  # don't attribute another card's memory to this process
        used, free, total = (float(v.strip()) / 1024 for v in out[0].split(','))
        return {'used_gib': used, 'free_gib': free, 'total_gib': total}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def ram_sample(pid=None):
    try:
        import psutil
        vm = psutil.virtual_memory()
        data = {'available_gib': vm.available/GIB, 'total_gib': vm.total/GIB}
        if pid:
            p = psutil.Process(pid)
            rss = 0
            for proc in [p, *p.children(recursive=True)]:
                try:
                    rss += proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            data['process_tree_rss_gib'] = rss/GIB
        return data
    except Exception:
        return None


def stop_process(proc):
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        try:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], timeout=15,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(timeout=10)


def run_child(cmd, logfile, timeout):
    """Redirect to disk; polling avoids deadlock on a full pipe or silent compile/load."""
    start = time.monotonic(); next_print = 0; samples = []
    initial_gpu = gpu_sample(); initial_ram = ram_sample()
    with logfile.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONIOENCODING':'utf-8'},
                                start_new_session=(os.name != 'nt'))
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > timeout:
                    raise TimeoutError(f'Trainer exceeded {timeout} seconds: {logfile}')
                ram = ram_sample(proc.pid); gpu = gpu_sample()
                samples.append({'seconds': round(elapsed, 2), 'gpu': gpu, 'ram': ram})
                # Avoid an extended Windows paging spiral. Record samples before stopping.
                if len(samples) >= 3 and all(s['ram'] and s['ram']['available_gib'] < 1.5 for s in samples[-3:]):
                    return {'exit_code': None, 'status':'RESOURCE_LIMIT', 'reason':'available system RAM below 1.5 GiB for three samples',
                            'seconds':elapsed,'initial_gpu':initial_gpu,'initial_ram':initial_ram,'samples':samples,'log':str(logfile)}
                if elapsed >= next_print:
                    print(f'  {logfile.stem}: {elapsed:.0f}s | GPU {gpu or "unavailable"} | RAM {ram or "unavailable"}', flush=True)
                    next_print = elapsed + 30
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            code = proc.returncode
        finally:
            stop_process(proc)
    text = logfile.read_text(encoding='utf-8', errors='replace')
    # Only explicit CUDA OOM is a resource-bound exploration result; other crashes are defects.
    oom = bool(re.search(r'CUDA out of memory|torch\.(?:cuda\.)?OutOfMemoryError', text, re.I))
    return {'exit_code':code, 'status':'PASS' if code == 0 else 'OOM' if oom else 'FAIL',
            'seconds':round(time.monotonic()-start,3),'initial_gpu':initial_gpu,'initial_ram':initial_ram,
            'samples':samples,'log':str(logfile)}


def memory_metrics(result):
    text = Path(result['log']).read_text(encoding='utf-8', errors='replace')
    mem = [json.loads(m) for m in re.findall(r'\[OFTv2\] epoch memory: (\{[^\n]+\})', text)]
    epochs = [{'epoch':int(e), 'seconds_per_microbatch':float(t), 'moving_loss':float(loss), 'step':int(step)}
              for e,loss,step,t in re.findall(r'epoch (\d+)/\d+\s+avr_loss=([\d.eE+-]+)\s+step=(\d+)\s+([\d.]+)s/step', text)]
    gs = [s['gpu']['used_gib'] for s in result['samples'] if s['gpu']]
    rs = [s['ram']['available_gib'] for s in result['samples'] if s['ram']]
    rss = [s['ram']['process_tree_rss_gib'] for s in result['samples'] if s['ram'] and 'process_tree_rss_gib' in s['ram']]
    return {'epochs':epochs, 'epoch_memory':mem,
            'peak_allocated_gib':max((m['peak_allocated_bytes']/GIB for m in mem), default=None),
            'peak_reserved_gib':max((m['peak_reserved_bytes']/GIB for m in mem), default=None),
            'sampled_device_used_gib':max(gs,default=None), 'minimum_available_ram_gib':min(rs,default=None),
            'sampled_peak_process_tree_rss_gib':max(rss,default=None)}


def may_continue(metrics, initial_gpu):
    """Do not search more aggressive swaps when observed headroom is small."""
    if metrics['minimum_available_ram_gib'] is not None and metrics['minimum_available_ram_gib'] < 2.5:
        return False, 'system RAM headroom under 2.5 GiB'
    if initial_gpu is None:
        return False, 'device-wide VRAM unavailable; no aggressive exploration'
    peak = metrics['peak_reserved_gib']
    if peak is None or peak + MARGIN >= initial_gpu['free_gib']:
        return False, 'reserved VRAM plus safety margin reaches starting free VRAM'
    used = metrics['sampled_device_used_gib']
    if used is not None and used + .35 >= initial_gpu['total_gib']:
        return False, 'sampled total device usage leaves under .35 GiB'
    return True, 'headroom sufficient to try next candidate, not a guarantee'


def fixture(root, width, height, count):
    import torch
    from PIL import Image, ImageDraw
    from fizgig.dataset.config import BlueprintGenerator, ConfigSanitizer, generate_dataset_group_by_blueprint, load_user_config
    from fizgig.families.cache import save_latents, save_cond, save_cond_file
    from fizgig.families.moss_image import MOSS_IMAGE
    images=root/'images'; cache=root/'cache'; images.mkdir(parents=True); cache.mkdir()
    for i in range(count):
        im=Image.new('RGB',(width,height),(30+i*20,60,90)); draw=ImageDraw.Draw(im)
        draw.rectangle((width//4,height//4,width*3//4,height*3//4),fill=(180,100,50))
        im.save(images/f'fixture{i:02}.png')
        (images/f'fixture{i:02}.txt').write_text('synthetic geometric fixture',encoding='utf-8')
        mask=Image.new('L',(width,height),0); ImageDraw.Draw(mask).rectangle((width//4,height//4,width*3//4,height*3//4),fill=255)
        mask.save(images/f'fixture{i:02}-masklabel.png')
    config=root/'dataset.toml'
    config.write_text(f'[general]\nresolution = [{width}, {height}]\ncaption_extension = ".txt"\nbatch_size = 1\nnum_repeats = 1\nenable_bucket = false\n[[datasets]]\nimage_directory = {json.dumps(images.as_posix())}\ncache_directory = {json.dumps(cache.as_posix())}\n',encoding='utf-8')
    bp=BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(str(config)),argparse.Namespace(),architecture=MOSS_IMAGE.arch_id)
    ds=generate_dataset_group_by_blueprint(bp.dataset_group).datasets[0]
    n=0
    for bucket,batch in ds.retrieve_latent_cache_batches(1):
        require(tuple(bucket[-2:])==(width,height),f'Unexpected actual bucket {bucket}; expected {(width,height)}')
        for item in batch:
            g=torch.Generator().manual_seed(24680+int(Path(item.item_key).stem[-2:]))
            save_latents(MOSS_IMAGE,item,torch.randn(128,height//16,width//16,generator=g))
            save_cond(MOSS_IMAGE,item,{'hidden_states':torch.randn(8,4096,generator=g).bfloat16()})
            n+=1
    require(n==count, f'Fixture count mismatch: {n}/{count}')
    save_cond_file(MOSS_IMAGE,str(cache/'uncond_mossimage_te.safetensors'),'',{'hidden_states':torch.zeros(8,4096,dtype=torch.bfloat16)})
    return config


def command(model,cfg,out,swap,width,height,optimizer='adamw',eps=1e-8,ema=False,resume='', *, parser=None):
    from fizgig.families.moss_image import MOSS_IMAGE
    from fizgig.families import form,launch
    from fizgig.oftv2.gui import LABEL
    v={**form.DEFAULTS,'FAMILY_KIND':'standard','NETWORK_TYPE':LABEL,'OFTV2_BLOCK_SIZE':'16',
       'OFTV2_INIT_WEIGHTS':'','RESUME_TRAINING':str(resume),'LORA_NAME':'probe','LORA_OUTPUT_DIR':str(out),
       'MAX_TRAIN_EPOCHS':str(EPOCHS),'SEED':str(SEED),'LEARNING_RATE':'5e-5','LR_SCHEDULER':'constant','LR_WARMUP_STEPS':'0',
       'OPTIMIZER_TYPE':optimizer,'OPTIMIZER_ARGS':f'eps={eps} betas=0.9,0.999 weight_decay=0.01',
       'GRADIENT_ACCUMULATION':'4','MAX_GRAD_NORM':'1.0','CAPTION_DROPOUT':'0',
       'FAMILY_PRECISION':launch.PRECISION_LABELS['int8'],'BLOCKS_SWAP':str(swap),'COMPILE_BLOCKS':'off',
       'FAMILY_EMA':'0.98 (recommended)' if ema else 'Off','MASKED_TRAINING':True,'MASK_FLOOR':'0.2',
       'DATASET_MEGAPIXELS':str(width*height/1e6),'SAVE_STATE':True,'SAVE_STATE_ON_TRAIN_END':True,
       'SAVE_EVERY_N_EPOCHS':'1','KEEP_LAST_N_STATES':'3','SAMPLE_ENABLED':False,'ENABLE_CACHE':False}
    st=form.inputs(MOSS_IMAGE,v,models={'moss_image_dit':str(model)},python=sys.executable,repo_dir=str(ROOT),
                   image_folder=str(cfg.parent/'images'),cache_root=str(cfg.parent/'cache'),samples_dir=str(out/'sample'))
    st['DATASET_CONFIG']=str(cfg)
    cmd=launch.train_command(MOSS_IMAGE,st,launch.LaunchPlan())
    if parser is None:
        from fizgig.families.train import setup_parser
        parser=setup_parser()
    args=parser.parse_args(cmd[2:])
    require(args.network_type=='oftv2' and args.oftv2_block_size==16 and args.precision=='int8' and args.blocks_to_swap==swap
            and args.compile_blocks=='off' and args.gradient_accumulation_steps==4 and args.seed==SEED
            and args.optimizer_type==optimizer and args.learning_rate==5e-5 and args.masked_training
            and args.max_train_epochs==EPOCHS and args.mask_floor==.2 and args.caption_dropout==0
            and args.lr_scheduler=='constant' and args.lr_warmup_steps==0
            and args.ema_decay==(.98 if ema else 0) and args.save_state and args.save_state_on_train_end,
            'Unexpected GUI-generated training command')
    return [cmd[0],'-u',*cmd[1:]]


def rotation_statistics(weights):
    """CPU-only distribution across every independent rotation block, not per-layer maxima."""
    import torch
    from fizgig.oftv2.rotation import OFTv2Rotation
    values = [[],[],[]]
    with torch.no_grad():
        for t in weights.values():
            require(t.ndim==2 and t.shape[1]==120 and t.dtype==torch.float32 and torch.isfinite(t).all(), 'Invalid packed rotation')
            m=OFTv2Rotation(t.shape[0]*16,16); m.weight.copy_(t)
            q=m.skew(); r=m.rotation(); eye=torch.eye(16)
            for series, v in zip(values,(q.norm(dim=(-2,-1)),(r-eye).norm(dim=(-2,-1)),(r.mT@r-eye).norm(dim=(-2,-1)))):
                series.append(v)
    out={}
    for key, series in zip(('generator_frobenius','rotation_displacement','orthogonality_error'),values):
        t=torch.cat(series); require(torch.isfinite(t).all(),f'Nonfinite {key}')
        out[key]={'median':t.median().item(),'p95':torch.quantile(t,.95).item(),'max':t.max().item(),'count':t.numel()}
    return out


def verify_state(out,epoch,count,optimizer,eps,swap,ema,precision="int8"):
    import torch
    from safetensors.torch import load_file
    from safetensors import safe_open
    from fizgig.oftv2.trainer import optimizer_moments
    state=out/f'probe-{epoch:06d}-state'; meta=json.loads((state/'training_state.json').read_text(encoding='utf-8'))
    updates=epoch*math.ceil(count/4); settings=meta['oftv2']['settings']
    require(meta['epoch']==epoch and meta['global_step']==epoch*count and meta['oftv2_scheduler']['last_epoch']==updates, 'Step mismatch')
    require(settings['precision']==precision and settings['swap']==swap and settings['seed']==SEED, 'Memory plan or seed mismatch')
    require(meta['optimizer']==('AdamW8bit' if optimizer=='adamw8bit' else 'AdamW'),'Wrong optimizer class')
    sd=torch.load(state/'optimizer.pt',map_location='cpu',weights_only=True)
    require(len(sd['state'])==252,'Optimizer entry count mismatch')
    for g in sd['param_groups']:
        require(g['eps']==eps and tuple(g['betas'])==(.9,.999) and g['weight_decay']==.01,'Optimizer hyperparameters differ')
    for e in sd['state'].values():
        require(int(e['step'])==updates,'Optimizer step mismatch')
        if optimizer=='adamw8bit':
            require(all(optimizer_moments(e)[k].dtype==torch.uint8 for k in ('state1','state2')),'Nonquantized moment')
    weights=load_file(str(state/'lora.safetensors'))
    require(len(weights)==252 and sum(t.numel() for t in weights.values())==PARAMETERS,'Wrong adapter size')
    require(any(torch.count_nonzero(t) for t in weights.values()),'No learning updates')
    require((state/'ema.pt').is_file()==ema,'EMA presence mismatch')
    if ema:
        e=torch.load(state/'ema.pt',map_location='cpu',weights_only=True); require(e['n']==updates,'EMA step mismatch')
    final=out/('probe-raw.safetensors' if ema else 'probe.safetensors') if epoch==EPOCHS else out/('probe-000001-raw.safetensors' if ema else 'probe-000001.safetensors')
    with safe_open(str(final),framework='pt') as f:
        require(f.metadata()['oftv2_weights']=='raw' and set(f.keys())==set(weights),'Wrong export metadata or keys')
        for k in f.keys():
            require(torch.equal(f.get_tensor(k),weights[k]),'Export differs from raw checkpoint')
    return {'state':str(state),'export':str(final),'updates':updates,'settings':settings,
            'rotation':rotation_statistics(weights),'state_bytes':sum(p.stat().st_size for p in state.iterdir() if p.is_file())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=1200,help='Maximum seconds per trainer subprocess')
    a=p.parse_args(); report_path=a.report.resolve(); report_path.parent.mkdir(parents=True,exist_ok=True)
    workspace=report_path.parent/('gate4b1_run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())); workspace.mkdir()
    report={'schema':1,'status':'RUNNING','workspace':str(workspace),'trials':[],'notes':[], 'seed':SEED}
    def flush(): write_json(report_path,report)
    flush()
    try:
        import torch
        torch.set_num_threads(2)
        require(torch.cuda.is_available(),'CUDA unavailable'); require(a.model.is_file(),'Model file not found')
        require(a.timeout>0,'Timeout must be positive'); require(shutil.disk_usage(workspace).free/GIB>8,'Need at least 8 GiB free disk for isolated test exports')
        report.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),model=str(a.model.resolve()),gpu_initial=gpu_sample(),ram_initial=ram_sample())
        model=a.model.resolve(); flush()
        def trial(name,cfg,w,h,count,swap,optimizer='adamw',eps=1e-8,ema=False,pause=False,required=True):
            print(f'\n--- {name}: {w}x{h}, swap {swap}, {optimizer}, eps {eps} ---',flush=True)
            ram=ram_sample()
            require(ram is None or ram['available_gib']>=4, 'Less than 4 GiB system RAM available before trial; stop and return report')
            out=workspace/name; out.mkdir()
            e={'name':name,'status':'RUNNING','required':required,'width':w,'height':h,'swap':swap,'optimizer':optimizer,'eps':eps,'ema':ema,'runs':[]}
            report['trials'].append(e); flush()
            try:
                if pause: (out/'.pause_requested').touch()
                res=run_child(command(model,cfg,out,swap,w,h,optimizer,eps,ema),out/'train_console.txt',a.timeout)
                e['runs'].append(res); e['metrics']=memory_metrics(res); flush()
                if res['status']!='PASS':
                    e['status']=res['status']; flush()
                    if required or res['status'] in ('FAIL','RESOURCE_LIMIT'): raise RuntimeError(f'{name}: {res["status"]}; see {res["log"]}')
                    return e
                if pause:
                    e['paused_state']=verify_state(out,1,count,optimizer,eps,swap,ema)
                    (out/'.pause_requested').unlink(missing_ok=True)
                    res2=run_child(command(model,cfg,out,swap,w,h,optimizer,eps,ema,e['paused_state']['state']),out/'resume_console.txt',a.timeout)
                    e['runs'].append(res2); e['resume_metrics']=memory_metrics(res2); flush()
                    require(res2['status']=='PASS',f'{name} resume failed: {res2["log"]}')
                for metrics,expected in [(e['metrics'],1 if pause else EPOCHS)] + ([(e['resume_metrics'],1)] if pause else []):
                    require(len(metrics['epochs'])==expected and len(metrics['epoch_memory'])==expected, 'Missing epoch telemetry')
                e['final']=verify_state(out,EPOCHS,count,optimizer,eps,swap,ema)
                loss=[json.loads(line) for line in (out/'.fizgig_loss_probe.jsonl').read_text(encoding='utf-8').splitlines()]
                require([x['s'] for x in loss]==list(range(1,count*EPOCHS+1)) and all(math.isfinite(x['l']) for x in loss),'Missing/nonfinite loss trace')
                e['loss']=loss
                e['status']='PASS'; return e
            except BaseException:
                if e['status']=='RUNNING': e['status']='FAIL'
                e['traceback']=traceback.format_exc(); raise
            finally:
                flush(); print(name+': '+e['status'],flush=True)
        # Identical synthetic cache, seed, explicit hyperparameters and pause/resume for all optimizer comparisons.
        configs={}
        for w,h,count in [(512,512,8),(1024,1024,4),(1408,1408,4),(768,1344,4),(1024,1920,4)]:
            cfg=fixture(workspace/f'dataset_{w}x{h}',w,h,count)
            configs[w,h]=cfg
            command(model,cfg,workspace/'preflight_unused',36,w,h)
        report['fixture_preflight']='PASS'; flush()
        cfg=configs[512,512]
        for opt,eps in [('adamw',1e-8),('adamw8bit',1e-8),('adamw',1e-6),('adamw8bit',1e-6)]:
            trial(f'optimizer_{opt}_eps{eps:g}',cfg,512,512,8,36,opt,eps,pause=True)
        report['optimizer_comparison']={}
        for eps in (1e-8,1e-6):
            first,second=[e for e in report['trials'] if e['eps']==eps]
            arot=first['final']['rotation']; brot=second['final']['rotation']
            report['optimizer_comparison'][str(eps)]={
                'adamw':first['name'], 'adamw8bit':second['name'],
                'rotation_displacement_ratios':{k:brot['rotation_displacement'][k]/arot['rotation_displacement'][k]
                                                if arot['rotation_displacement'][k]>0 else None for k in ('median','p95','max')},
                'mean_microbatch_loss':{e['optimizer']:sum(x['l'] for x in e['loss'])/len(e['loss']) for e in (first,second)}}
        flush()
        # Candidate order is conservative; skip more aggressive settings after a resource limit.
        for label,w,h,swaps,ema,rect in [('1mp',1024,1024,[36,32,28,24,20],True,(768,1344)),
                                        ('2mp',1408,1408,[40,38,36,32],False,(1024,1920))]:
            cfg=configs[w,h]
            qualified=[]; best=None
            for i,swap in enumerate(swaps):
                e=trial(f'{label}_swap{swap}',cfg,w,h,4,swap,ema=ema,required=(i==0))
                if e['status']!='PASS':
                    report['notes'].append(f'{label}: {e["status"]} at swap {swap}; lower swaps skipped'); flush(); break
                allowed,why=may_continue(e['metrics'],e['runs'][0]['initial_gpu']); e['exploration_guard']=why; flush()
                if allowed: qualified.append(e)
                if not allowed:
                    report['notes'].append(f'{label}: stop after swap {swap}: {why}'); flush(); break
            # Prefer fastest second epoch among measured headroom-qualified candidates. If none, probe only baseline.
            if qualified:
                best=min(qualified,key=lambda e:e['metrics']['epochs'][-1]['seconds_per_microbatch'])
            selected=best['swap'] if best else swaps[0]
            rw,rh=rect; rcfg=configs[rw,rh]
            e=trial(f'{label}_rectangle_swap{selected}',rcfg,rw,rh,4,selected,ema=ema,required=False)
            if e['status']!='PASS' and selected!=swaps[0]:
                e=trial(f'{label}_rectangle_baseline',rcfg,rw,rh,4,swaps[0],ema=ema,required=False)
            report['notes'].append(f'{label}: rectangular probe {e["status"]}; square candidate {selected}; Auto unchanged pending review'); flush()
        report['status']='PASS_GATE4B1_MEASUREMENTS'
        return 0
    except BaseException:
        report['status']='FAIL'; report['traceback']=traceback.format_exc(); print(report['traceback'],flush=True); return 1
    finally:
        flush(); print(report['status']+' — '+str(report_path),flush=True)
        # Return diagnostics only, never models, images, masks or cached tensors.
        try:
            archive=report_path.with_suffix('.zip')
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.write(report_path,report_path.name)
                for log in sorted(workspace.rglob('*console.txt')):
                    z.write(log,log.relative_to(workspace).as_posix())
            print('Upload report bundle: '+str(archive),flush=True)
        except OSError as exc:
            print('Could not bundle logs: '+str(exc)+'; JSON and logs remain on disk',flush=True)


if __name__=='__main__': raise SystemExit(main())
