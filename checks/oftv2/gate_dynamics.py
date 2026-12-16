"""Gate 4B3: correctness-first, portable, bounded training-dynamics qualification.
Uses synthetic cached inputs only. Production optimizer restrictions are unchanged.
"""
from __future__ import annotations
import argparse,json,math,os,shutil,sys,time,traceback,zipfile
from pathlib import Path
import gate_perf as perf
import gate_compile as gc
import gate_portable as gp
from dynamics_common import require,compare_files,close,read_trace,rotation_stats,hash_summary,file_bf16_hash,validate_extra_state
from fizgig.oftv2 import planner

ROOT=perf.ROOT
SHAPES={'1mp':((1024,1024),(768,1344)), 'halfmp':((704,704),(512,960)), 'quartermp':((512,512),(384,640))}
OPTARGS={'adamw':'eps=1e-08 betas=0.9,0.999 weight_decay=0.01',
         'adamw8bit':'eps=1e-06 betas=0.9,0.999 weight_decay=0.01',
         'muon':'adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5',
         'adafactor':'scale_parameter=False relative_step=False warmup_init=False weight_decay=0.01'}
OPTCLASS={'adamw':'AdamW','adamw8bit':'AdamW8bit','muon':'BatchedMuon','adafactor':'Adafactor'}


def set_flag(cmd,name,value):
    require(cmd.count(name)<=1,'Duplicate CLI option '+name)
    if name in cmd:cmd[cmd.index(name)+1]=str(value)
    else:cmd.extend([name,str(value)])


def build_command(model,cfg,out,p,s,shape,b,optimizer,lr,clip,accum,wd,epochs,resume=None):
    # Build the already qualified GUI command, then explicitly override only the
    # experimental axes. Do not bypass GUI restrictions in production.
    cmd=perf.command(model,cfg,out,s,*shape,ema=False,resume=str(resume or ''))
    args=OPTARGS[optimizer].replace('weight_decay=0.01',f'weight_decay={wd}')
    for k,v in {'--precision':p,'--oftv2_block_size':b,'--optimizer_type':optimizer,'--optimizer_args':args,
                '--learning_rate':lr,'--max_grad_norm':clip,'--gradient_accumulation_steps':accum,'--max_train_epochs':epochs}.items():set_flag(cmd,k,v)
    from fizgig.families.train import setup_parser
    parsed=setup_parser().parse_args(cmd[3:])
    require((parsed.precision,parsed.blocks_to_swap,parsed.oftv2_block_size,parsed.optimizer_type,parsed.learning_rate,parsed.max_grad_norm,parsed.gradient_accumulation_steps,parsed.max_train_epochs)==(p,s,b,optimizer,lr,clip,accum,epochs),'Unexpected trial arguments')
    return cmd


def child_command(cmd,out,loader,serial,trace,hash_base,fence=False,update_metrics=False):
    flags=['--loader',loader,'--observation-dir',str(out)]
    if serial:flags+=['--serial-swap']
    if fence:flags+=['--fenced-swap']
    if trace:flags+=['--trace']
    if hash_base:flags+=['--hash-base']
    if update_metrics:flags+=['--metrics']
    return [*cmd[:2],str(Path(__file__).with_name('dynamics_probe.py')),'--train-script',cmd[2],*flags,'--',*cmd[3:]]


def verify(out,epoch,epochs,precision,swap,b,opt,lr,clip,accum,wd):
    import torch
    from safetensors.torch import load_file
    from safetensors import safe_open
    from fizgig.oftv2.trainer import validate_optimizer_state
    state=out/f'probe-{epoch:06d}-state';meta=json.loads((state/'training_state.json').read_text(encoding='utf-8'));c=meta['oftv2'];s=c['settings'];updates=epoch*math.ceil(8/accum)
    require(meta['epoch']==epoch and meta['global_step']==epoch*8 and meta['oftv2_scheduler']['last_epoch']==updates,'Wrong epoch/microbatch/update count')
    require(c['block_size']==b and s['epochs']==epochs and s['steps_per_epoch']==8 and s['accum']==accum and s['precision']==precision and s['swap']==swap and s['optimizer']==opt and s['lr']==lr and s['max_grad_norm']==clip and s['ema']==0 and s['seed']==perf.SEED,'Resolved configuration mismatch')
    require(meta['optimizer']==OPTCLASS[opt],'Wrong actual optimizer class; no fallback accepted')
    weights=load_file(str(state/'lora.safetensors'));expected={k+'.oft_R.weight':tuple(shape) for k,shape in c['parameters']}
    require(set(weights)==set(expected) and len(weights)==252 and sum(x.numel() for x in weights.values())==planner.parameter_count(b),'Unexpected adapter layout or size')
    require(all(tuple(t.shape)==expected[k] and t.dtype==torch.float32 and bool(torch.isfinite(t).all()) for k,t in weights.items()) and any(bool(torch.count_nonzero(t)) for t in weights.values()),'Bad or unchanged weights')
    sd=torch.load(state/'optimizer.pt',map_location='cpu',weights_only=True)
    require(len(sd['param_groups'])==1 and sd['param_groups'][0]['weight_decay']==wd,'Unexpected weight decay or group count')
    require(sd['param_groups'][0]['lr']==lr,'Unexpected fixed learning rate')
    # Shape-only fresh proxy: no large CPU optimizer/adapter allocation in the runner.
    params=[torch.empty(shape,device='meta',dtype=torch.float32) for _,shape in c['parameters']]
    group={**sd['param_groups'][0],'params':params};proxy=type(OPTCLASS[opt],(),{})();proxy.param_groups=[group]
    if opt in ('muon','adafactor'):validate_extra_state(sd,proxy,updates)
    else:validate_optimizer_state(sd,proxy,updates)
    require((state/'rng.pt').is_file() and not (state/'ema.pt').exists(),'Missing RNG or unexpected EMA state')
    export=out/('probe.safetensors' if epoch==epochs else f'probe-{epoch:06d}.safetensors')
    with safe_open(str(export),framework='pt') as f:
        require(f.metadata()['oftv2_weights']=='raw' and f.metadata()['oftv2_block_size']==str(b) and set(f.keys())==set(weights),'Wrong export format')
        require(all(torch.equal(f.get_tensor(k),v) for k,v in weights.items()),'Export differs from state')
    stats=rotation_stats(weights,b)
    require(stats['orthogonality_error']['max']<=1e-3 and stats['exact_cayley_error']['max']<=1e-3,'Rotation accuracy outside short-run screening bound')
    return dict(state=str(state),export=str(export),updates=updates,settings=s,rotation=stats,state_bytes=sum(x.stat().st_size for x in state.iterdir() if x.is_file()))


def compare_runs(a,b):
    result=compare_files(a['final']['export'],b['final']['export'])
    la,lb=a['loss'],b['loss'];require(len(la)==len(lb),'Loss count mismatch')
    result['max_relative_loss_error']=max(abs(x['l']-y['l'])/max(abs(x['l']),1e-6) for x,y in zip(la,lb))
    result['first4_loss_match']=all(x['l']==y['l'] for x,y in zip(la[:4],lb[:4]))
    result['screen_pass']=close(result) and result['max_relative_loss_error']<=.05
    return result


def compare_trace(a,b):
    ra,rb=a['observations'][0],b['observations'][0]
    aa,bb=Path(a['output'])/'initial',Path(b['output'])/'initial';result={'inputs':[],'snapshots':{}}
    require(len(ra['inputs'])==len(rb['inputs'])==4,'Missing first-window inputs')
    for x,y in zip(ra['inputs'],rb['inputs']):
        result['inputs'].append(dict(match=all(x[k]==y[k] for k in ('latents','cond','rng','mask','t')),loss_a=x['loss'],loss_b=y['loss']))
    labels=[f'backward_{i:02d}' for i in range(1,5)]+['first_postclip_gradient','first_updated_weights']
    require(ra['trace']==rb['trace']==labels,'Trace labels missing or unexpected')
    for label in labels:
        m=compare_files(aa/(label+'.safetensors'),bb/(label+'.safetensors'));m['screen_pass']=close(m,.999,.03) if 'gradient' in label or 'backward' in label else close(m);result['snapshots'][label]=m
    result['screen_pass']=all(x['match'] for x in result['inputs']) and all(m['screen_pass'] for m in result['snapshots'].values())
    return result


def baseline_pass(a,b):
    return all(t and t['status']=='PASS' for t in (a,b))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--timeout',type=int,default=2400);p.add_argument('--max-trials',type=int,default=30);p.add_argument('--quick',action='store_true',help='Skip optional setting sweeps after optimizer/loader qualification');a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4b3_run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r=dict(schema=1,status='RUNNING',workspace=str(work),trials=[],skips=[],comparisons={},notes=[]);halt=False;cfgs={}
    def flush():perf.write_json(rp,r)
    def skip(name,reason):r['skips'].append(dict(name=name,reason=reason));print('SKIP '+name+': '+reason,flush=True);flush()
    def stop(reason):r['status']='PARTIAL_RESOURCE_LIMIT' if halt else 'BLOCKED_CORRECTNESS';r['notes'].append(reason);flush();return 1
    try:
        import torch
        torch.set_num_threads(2)
        require(a.model.is_file() and a.timeout>0 and a.max_trials>=8,'Need model, positive timeout and at least 8 trials')
        require(shutil.disk_usage(work).free/perf.GIB>=16,'Need at least 16 GiB free disk for isolated qualification artifacts')
        os.environ.pop('FIZGIG_OFTV2_PROFILE',None);require(not os.environ.get('FIZGIG_SIM_VRAM_GB'),'Disable simulated VRAM')
        h=gp.probe();hw=h['fingerprint'];r['hardware']=h;perf.gpu_sample=lambda:gp.selected_gpu(hw);card=hw['total_bytes']/perf.GIB;model=a.model.resolve();flush()
        def fit(label,b=16,precision='auto',swap=-1,optimizer='adamw'):
            g=perf.gpu_sample();free=min(h['free_gib'],g['free_gib']) if g else h['free_gib'];mp=max(w*hh/1e6 for w,hh in SHAPES[label])
            fs=planner.candidates(precision,swap,mp,b,free,card,native_bf16=hw['native_bf16'],int8_ok=h['int8_ok'])
            # Temporary batched Newton-Schulz workspaces can exceed AdamW memory; reserve extra for native Muon.
            extra=(.45+planner.parameter_count(b)*8/perf.GIB) if optimizer=='muon' else .15 if optimizer=='adafactor' else 0.
            return next(((pp,ss) for pp,ss,need,margin in fs if need+margin+extra<=free),None)
        def trial(name,label,precision,swap,*,b=16,opt='adamw',lr=5e-5,clip=1.,accum=4,wd=.01,epochs=2,loader='standard',serial=False,fence=False,trace=False,hash_base=False,pause=False,update_metrics=False):
            nonlocal halt
            if halt or len(r['trials'])>=a.max_trials:skip(name,'resource stop or trial budget');return None
            ram=perf.ram_sample()
            if (ram and ram['available_gib']<4) or shutil.disk_usage(work).free/perf.GIB<3:
                halt=True;skip(name,'host RAM or disk guard');return None
            if not fit(label,b,precision,swap,opt):skip(name,'conservative fit estimate does not pass');return None
            out=work/name;out.mkdir();t=dict(name=name,status='RUNNING',label=label,output=str(out),precision=precision,swap=swap,block_size=b,optimizer=opt,lr=lr,clip=clip,accum=accum,wd=wd,epochs=epochs,loader=loader,serial=serial,fence=fence,trace=trace,update_metrics=update_metrics,runs=[],observations=[]);r['trials'].append(t);flush();print('\n--- '+name+' ---',flush=True)
            try:
                if label not in cfgs:cfgs[label]=gc.mixed_fixture(work/('dataset_'+label),*SHAPES[label])
                if pause:(out/'.pause_requested').touch()
                cmd=build_command(model,cfgs[label],out,precision,swap,SHAPES[label][0],b,opt,lr,clip,accum,wd,epochs)
                for part in ('initial','resume') if pause else ('initial',):
                    obs=out/part;obs.mkdir();res=perf.run_child(child_command(cmd,obs,loader,serial,trace and part=='initial',hash_base,fence,update_metrics),out/(part+'_console.txt'),a.timeout);t['runs'].append(res);m=perf.memory_metrics(res);t.setdefault('metrics',[]).append(m);ob=read_trace(obs);t['observations'].append(ob);flush()
                    if res['status']!='PASS':
                        t['status']=res['status'];halt=res['status']=='RESOURCE_LIMIT';return t
                    require(ob and ob['optimizer']==OPTCLASS[opt] and ob['updates']==math.ceil(8/accum)*(1 if pause and part=='initial' else epochs-1 if part=='resume' else epochs),'Actual optimizer hook/update count mismatch')
                    if hash_base:require(ob['base_after']['match'],'Frozen base mutation')
                    if update_metrics:require(len(ob['update_metrics'])==ob['updates'],'Missing gradient/update metrics')
                    log=Path(res['log']).read_text(encoding='utf-8',errors='replace')
                    require('PASS_DYNAMICS_CHILD' in log,'Child completion marker missing')
                    require(len(m['epochs'])==len(m['epoch_memory'])==(1 if pause and part=='initial' else epochs-1 if part=='resume' else epochs),'Missing epoch telemetry')
                    if precision=='int8':require(all(x.get('int8_fallback_calls',-1)==0 for x in m['epoch_memory']),'INT8 fallback used or telemetry missing')
                    if loader=='stream':require('loading it a Linear at a time' in log,'INT8 stream not used')
                    elif loader=='bf16_stream':require('BF16 tensor-by-tensor load completed' in log,'BF16 stream not used')
                    if pause and part=='initial':
                        t['paused']=verify(out,1,epochs,precision,swap,b,opt,lr,clip,accum,wd);(out/'.pause_requested').unlink(missing_ok=True)
                        cmd=build_command(model,cfgs[label],out,precision,swap,SHAPES[label][0],b,opt,lr,clip,accum,wd,epochs,t['paused']['state'])
                t['final']=verify(out,epochs,epochs,precision,swap,b,opt,lr,clip,accum,wd)
                t['loss']=[json.loads(x) for x in (out/'.fizgig_loss_probe.jsonl').read_text(encoding='utf-8').splitlines()]
                require([x['s'] for x in t['loss']]==list(range(1,8*epochs+1)) and all(math.isfinite(x['l']) for x in t['loss']),'Incomplete/nonfinite loss trace')
                t['status']='PASS';return t
            except Exception:
                t['status']='FAIL';t['traceback']=traceback.format_exc();print(t['traceback'],flush=True);return t
            finally:flush();print(name+': '+t['status'],flush=True)
        label=next((x for x in ('1mp','halfmp','quartermp') if fit(x)),None);require(label,'No safe baseline memory configuration');pp,ss=fit(label)
        # Lean baseline repeats preserve asynchronous scheduling; compare traced runs separately because copies may alter timing.
        base=trial('baseline_lean',label,pp,ss,hash_base=True);rep=trial('baseline_lean_repeat',label,pp,ss,hash_base=True)
        if not baseline_pass(base,rep):return stop('Required baseline failed; investigate before optimizer sweeps')
        r['comparisons']['lean']=compare_runs(base,rep);flush()
        tr=trial('baseline_trace',label,pp,ss,trace=True,hash_base=True);tr2=trial('baseline_trace_repeat',label,pp,ss,trace=True,hash_base=True)
        if not baseline_pass(tr,tr2):return stop('First-update diagnostic trial failed')
        r['comparisons']['trace']=compare_trace(tr,tr2);r['comparisons']['trace_final']=compare_runs(tr,tr2);r['comparisons']['lean_vs_trace']=compare_runs(base,tr);flush()
        def same_base(*ts):
            return len({x['observations'][0]['base']['sha256'] for x in ts})==1
        if not same_base(base,rep,tr,tr2):return stop('Identical loader runs produced different frozen model digests')
        serial=False;fenced=False;reference=base;trace_reference=tr
        if not (r['comparisons']['lean']['screen_pass'] and r['comparisons']['trace']['screen_pass'] and r['comparisons']['trace_final']['screen_pass'] and r['comparisons']['lean_vs_trace']['screen_pass']):
            if not ss:return stop('Resident eager reproducibility failed; swapping is not active')
            sa=trial('serialized_trace',label,pp,ss,serial=True,trace=True,hash_base=True);sb=trial('serialized_trace_repeat',label,pp,ss,serial=True,trace=True,hash_base=True)
            if not baseline_pass(sa,sb):return stop('Serialized-swap diagnostic trial failed')
            r['comparisons']['serialized_trace']=compare_trace(sa,sb);r['comparisons']['serialized_final']=compare_runs(sa,sb)
            r['comparisons']['eager_vs_serialized_first_update']=compare_trace(tr,sa);flush()
            if not same_base(base,sa,sb) or not (r['comparisons']['serialized_trace']['screen_pass'] and r['comparisons']['serialized_final']['screen_pass']):return stop('Reproducibility screening still fails with serialized swaps; do not interpret optimizer sweeps')
            # One lean serialized comparison to reduce risk that tracing itself hid a race.
            sl=trial('serialized_lean',label,pp,ss,serial=True,hash_base=True)
            if not sl or sl['status']!='PASS' or not same_base(base,sl):return stop('Lean serialized control failed')
            r['comparisons']['serialized_lean']=compare_runs(sa,sl);flush()
            if not r['comparisons']['serialized_lean']['screen_pass']:return stop('Serialized trace does not match lean serialized training')
            serial=True;reference=sl;trace_reference=sa
            fa=trial('fenced_trace',label,pp,ss,fence=True,trace=True,hash_base=True)
            fb=trial('fenced_lean',label,pp,ss,fence=True,hash_base=True)
            if baseline_pass(fa,fb) and same_base(base,fa,fb):
                r['comparisons']['fenced_trace_vs_serialized']=compare_trace(sa,fa)
                r['comparisons']['fenced_lean_vs_serialized']=compare_runs(sl,fb)
                r['comparisons']['fenced_trace_vs_lean']=compare_runs(fa,fb);flush()
                if all(r['comparisons'][k]['screen_pass'] for k in ('fenced_trace_vs_serialized','fenced_lean_vs_serialized','fenced_trace_vs_lean')):
                    serial=False;fenced=True;reference=fb;trace_reference=fa
            r['notes'].append('Sweeps use an experimental swap mode; no production promotion or speed guarantee')
        r['controlled_mode']='serialized' if serial else 'fenced' if fenced else 'normal';flush()
        # Exact base tensor parity and same-config paused resume for the INT8 streaming loader.
        if pp=='int8':
            stream=trial('stream_int8_resume',label,pp,ss,loader='stream',serial=serial,fence=fenced,hash_base=True,pause=True)
            if not stream or stream['status']!='PASS':return stop('Required streaming loader/resume trial failed')
            if not same_base(reference,stream) or any(o['base']['sha256']!=reference['observations'][0]['base']['sha256'] for o in stream['observations']):return stop('Streamed INT8 weights/scales differ from standard loading')
            r['comparisons']['stream_int8_resume']=compare_runs(reference,stream);flush()
            if not r['comparisons']['stream_int8_resume']['screen_pass']:
                # Separate loader and epoch-boundary effects before reporting the blocker.
                unpaused=trial('stream_int8_uninterrupted_diagnostic',label,pp,ss,loader='stream',serial=serial,fence=fenced,hash_base=True)
                paused=trial('standard_resume_diagnostic',label,pp,ss,serial=serial,fence=fenced,hash_base=True,pause=True)
                if unpaused and unpaused['status']=='PASS':r['comparisons']['stream_uninterrupted']=compare_runs(reference,unpaused)
                if paused and paused['status']=='PASS':r['comparisons']['standard_resume']=compare_runs(reference,paused)
                return stop('Streamed INT8 full-resume comparison exceeds established screen; diagnostic controls included when eligible')
        else:skip('stream_int8_resume','baseline is BF16; INT8 loader parity not established on this host')
        # BF16 stream reads one tensor at a time. Check every frozen tensor against an independent raw-file oracle.
        f=fit(label,16,'bf16')
        if f:
            # BF16 swap retains almost the full 10 GB source in host RAM; do not run on a tight host.
            ram=perf.ram_sample()
            if ram and ram['available_gib']<13 and f[1]>0:skip('stream_bf16','less than 13 GiB available RAM for swapped BF16')
            else:
                bf=trial('stream_bf16',label,*f,loader='bf16_stream',serial=serial,fence=fenced,hash_base=True)
                if bf and bf['status']=='PASS':
                    direct=file_bf16_hash(model);observed=json.loads((Path(bf['output'])/'initial'/'base_initial.json').read_text(encoding='utf-8'));r['comparisons']['stream_bf16_oracle']=hash_summary(observed,direct);flush()
                    if not r['comparisons']['stream_bf16_oracle']['match']:return stop('Streamed BF16 differs from raw checkpoint oracle')
                elif bf and bf['status'] not in ('OOM','RESOURCE_LIMIT'):return stop('BF16 stream correctness trial failed')
        else:skip('stream_bf16','no conservative BF16 fit')
        # Prodigy is deliberately not injected into the trainer until its scheduler-less
        # resume contract is designed. Test the real optimizer on packed gradient replay instead.
        if not halt:
            src=Path(trace_reference['output'])/'initial'/'first_postclip_gradient.safetensors'
            replay=perf.run_child([sys.executable,'-u',str(Path(__file__).with_name('dynamics_replay.py')),'--gradient',str(src),'--report',str(work/'replay.json')],work/'replay_console.txt',a.timeout)
            r['replay_run']=replay
            if (work/'replay.json').exists():r['replay']=json.loads((work/'replay.json').read_text(encoding='utf-8'))
            flush()
        # Use matched smaller buckets to make a broad smoke sweep tractable; independent baseline for this size.
        label2=next((x for x in ('quartermp','halfmp',label) if fit(x,16,pp)),None);require(label2,'No dynamics sweep fit');p2,s2=fit(label2,16,pp)
        anchor=trial('sweep_adamw_reference',label2,p2,s2,serial=serial,fence=fenced,pause=True,update_metrics=True)
        if not anchor or anchor['status']!='PASS':return stop('Sweep reference/resume failed')
        anchor_lean=trial('sweep_adamw_uninterrupted',label2,p2,s2,serial=serial,fence=fenced,update_metrics=True)
        if not anchor_lean or anchor_lean['status']!='PASS':return stop('Sweep uninterrupted reference failed')
        r['comparisons']['sweep_resume_control']=compare_runs(anchor_lean,anchor);flush()
        if not r['comparisons']['sweep_resume_control']['screen_pass']:return stop('Sweep pause/resume does not match uninterrupted control')
        for opt in ('muon','adafactor','adamw8bit'):
            f=fit(label2,16,p2,s2,opt)
            if not f:skip(opt,'extra optimizer workspace guard');continue
            t=trial('sweep_'+opt,label2,*f,opt=opt,serial=serial,fence=fenced,pause=True,update_metrics=True)
            if t and t['status']=='PASS':r['comparisons'][opt+'_vs_adamw']=compare_runs(anchor,t);r['comparisons'][opt+'_vs_adamw'].pop('screen_pass');flush()
            elif t and t['status']=='RESOURCE_LIMIT':break
        if not a.quick:
            for name,kwargs in [('lr_1e5',dict(lr=1e-5)),('lr_1e4',dict(lr=1e-4)),('lr_3e4',dict(lr=3e-4)),('clip_off',dict(clip=0.)),('clip_5',dict(clip=5.)),('wd_0',dict(wd=0.)),('wd_0p1',dict(wd=.1)),('accum_1',dict(accum=1)),('accum_8',dict(accum=8))]:
                t=trial(name,label2,p2,s2,serial=serial,fence=fenced,update_metrics=True,**kwargs)
                if t and t['status']=='PASS':r['comparisons'][name+'_vs_adamw']=compare_runs(anchor_lean,t);r['comparisons'][name+'_vs_adamw'].pop('screen_pass');flush()
            # Block sizes at the real target resolution, or skip when the conservative estimate cannot fit.
            for b in (8,32,64):
                f=fit(label,b,pp,ss) or fit(label,b,pp)
                if f:trial('block_'+str(b),label,*f,b=b,serial=serial,fence=fenced,update_metrics=True)
                else:skip('block_'+str(b),'no conservative fit at the baseline resolution')
        r['optional_failures']=[dict(name=t['name'],status=t['status']) for t in r['trials'] if t['status']!='PASS'];r['status']='PARTIAL_RESOURCE_LIMIT' if halt else 'PASS_GATE4B3_MEASUREMENTS';return 1 if halt else 0
    except BaseException:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True);return 1
    finally:
        flush()
        with zipfile.ZipFile(rp.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(rp,rp.name)
            for log in sorted(work.rglob('*console.txt')):z.write(log,log.relative_to(work).as_posix())
            if (work/'replay.json').exists():z.write(work/'replay.json','replay.json')
        print(r['status']+' — upload '+str(rp.with_suffix('.zip')),flush=True)

if __name__=='__main__':raise SystemExit(main())
