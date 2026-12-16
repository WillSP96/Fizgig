"""Gate 4B3-R1: reference-based correctness, backend controls, and training dynamics.
Uses synthetic cached inputs only. Production optimizer restrictions are unchanged.
"""
from __future__ import annotations
import argparse,json,math,os,shutil,sys,time,traceback,zipfile
from pathlib import Path
import sys
_ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(_ROOT/"src"),str(Path(__file__).resolve().parent)]
import gate_perf as perf
import gate_compile as gc
import gate_portable as gp
from dynamics_common import require,compare_files,close,read_trace,rotation_stats,hash_summary,file_bf16_hash,validate_extra_state
from fizgig.oftv2 import planner
from r1_checks import first_update,epsilon_replay,behavior,gradient_screen
from gate_dynamics import verify,compare_runs,compare_trace,baseline_pass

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


def build_command(model,cfg,out,p,s,shape,b,optimizer,lr,clip,accum,wd,epochs,resume=None,eps=None):
    # Build the already qualified GUI command, then explicitly override only the
    # experimental axes. Do not bypass GUI restrictions in production.
    cmd=perf.command(model,cfg,out,s,*shape,ema=False,resume=str(resume or ''))
    args=OPTARGS[optimizer].replace('weight_decay=0.01',f'weight_decay={wd}')
    if eps is not None:
        require(optimizer=='adamw','Explicit epsilon experiment is AdamW only');args=args.replace('eps=1e-08',f'eps={eps}')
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
    return [*cmd[:2],str(Path(__file__).with_name('r1_probe.py')),'--train-script',cmd[2],*flags,'--',*cmd[3:]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--timeout',type=int,default=2400);p.add_argument('--max-trials',type=int,default=36);p.add_argument('--quick',action='store_true',help='Skip optional setting sweeps after optimizer/loader qualification');a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4b3r1_run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r=dict(schema=1,status='RUNNING',workspace=str(work),trials=[],skips=[],comparisons={},notes=[]);halt=False;cfgs={};base_digests={};fatal=False
    def flush():perf.write_json(rp,r)
    def skip(name,reason):r['skips'].append(dict(name=name,reason=reason));print('SKIP '+name+': '+reason,flush=True);flush()
    def stop(reason):r['status']='PARTIAL_RESOURCE_LIMIT' if halt else 'BLOCKED_CORRECTNESS';r['notes'].append(reason);flush();return 1
    try:
        import torch
        torch.set_num_threads(2)
        require(a.model.is_file() and a.timeout>0 and a.max_trials>=12,'Need model, positive timeout and at least 12 trials')
        require(shutil.disk_usage(work).free/perf.GIB>=16,'Need at least 16 GiB free disk for isolated qualification artifacts')
        os.environ.pop('FIZGIG_OFTV2_PROFILE',None);require(not os.environ.get('FIZGIG_SIM_VRAM_GB'),'Disable simulated VRAM')
        h=gp.probe();hw=h['fingerprint'];r['hardware']=h;perf.gpu_sample=lambda:gp.selected_gpu(hw);card=hw['total_bytes']/perf.GIB;model=a.model.resolve();flush()
        def fit(label,b=16,precision='auto',swap=-1,optimizer='adamw'):
            g=perf.gpu_sample();free=min(h['free_gib'],g['free_gib']) if g else h['free_gib'];mp=max(w*hh/1e6 for w,hh in SHAPES[label])
            if precision=='int8' and not h['int8_ok']:return None
            fs=planner.candidates(precision,swap,mp,b,free,card,native_bf16=hw['native_bf16'],int8_ok=h['int8_ok'])
            # Temporary batched Newton-Schulz workspaces can exceed AdamW memory; reserve extra for native Muon.
            extra=(.45+planner.parameter_count(b)*8/perf.GIB) if optimizer=='muon' else .15 if optimizer=='adafactor' else 0.
            return next(((pp,ss) for pp,ss,need,margin in fs if need+margin+extra<=free),None)
        def trial(name,label,precision,swap,*,b=16,opt='adamw',lr=5e-5,clip=1.,accum=4,wd=.01,epochs=2,loader='standard',serial=False,fence=False,trace=False,hash_base=True,pause=False,update_metrics=False,mode='normal',eps=None):
            nonlocal halt,fatal
            if halt or fatal or len(r['trials'])>=a.max_trials:skip(name,'resource stop or trial budget');return None
            ram=perf.ram_sample()
            if (ram and ram['available_gib']<4) or shutil.disk_usage(work).free/perf.GIB<3:
                halt=True;skip(name,'host RAM or disk guard');return None
            if not fit(label,b,precision,swap,opt):skip(name,'conservative fit estimate does not pass');return None
            out=work/name;out.mkdir();t=dict(name=name,status='RUNNING',label=label,output=str(out),precision=precision,swap=swap,block_size=b,optimizer=opt,lr=lr,clip=clip,accum=accum,wd=wd,epochs=epochs,loader=loader,serial=serial,fence=fence,trace=trace,update_metrics=update_metrics,mode=mode,eps=eps,runs=[],observations=[]);r['trials'].append(t);flush();print('\n--- '+name+' ---',flush=True)
            try:
                if label not in cfgs:cfgs[label]=gc.mixed_fixture(work/('dataset_'+label),*SHAPES[label])
                if pause:(out/'.pause_requested').touch()
                cmd=build_command(model,cfgs[label],out,precision,swap,SHAPES[label][0],b,opt,lr,clip,accum,wd,epochs,eps=eps)
                for part in ('initial','resume') if pause else ('initial',):
                    obs=out/part;obs.mkdir();os.environ['FIZGIG_R1_MODE']=mode
                    try:res=perf.run_child(child_command(cmd,obs,loader,serial,trace and part=='initial',hash_base,fence,update_metrics),out/(part+'_console.txt'),a.timeout)
                    finally:os.environ.pop('FIZGIG_R1_MODE',None)
                    t['runs'].append(res);m=perf.memory_metrics(res);t.setdefault('metrics',[]).append(m);ob=read_trace(obs);t['observations'].append(ob);flush()
                    if res['status']!='PASS':
                        t['status']=res['status'];halt=res['status']=='RESOURCE_LIMIT'
                        tail=Path(res['log']).read_text(encoding='utf-8',errors='replace')[-16000:]
                        t['failure_tail']=tail
                        return t
                    require(ob and ob['optimizer']==OPTCLASS[opt] and ob['updates']==math.ceil(8/accum)*(1 if pause and part=='initial' else epochs-1 if part=='resume' else epochs),'Actual optimizer hook/update count mismatch')
                    if hash_base:
                        require(ob['base_after']['match'],'Frozen base mutation')
                        digest=ob['base']['sha256']
                        require(precision not in base_digests or base_digests[precision]==digest,'Frozen base digest mismatch for same precision')
                        base_digests.setdefault(precision,digest)
                    if update_metrics:require(len(ob['update_metrics'])==ob['updates'],'Missing gradient/update metrics')
                    log=Path(res['log']).read_text(encoding='utf-8',errors='replace')
                    require('PASS_DYNAMICS_CHILD' in log and '[R1] mode='+mode in log,'Child completion/mode marker missing')
                    if mode=='weight_only':require('[R1] weight-only linears:' in log,'Weight-only path unverified')
                    if part=='resume':require('[R1] exact resumed adapter weights verified' in log and '[R1] exact resumed optimizer state verified' in log,'Missing exact restoration verification')
                    require(len(m['epochs'])==len(m['epoch_memory'])==(1 if pause and part=='initial' else epochs-1 if part=='resume' else epochs),'Missing epoch telemetry')
                    if precision=='int8':require(all(x.get('int8_fallback_calls',-1)==0 for x in m['epoch_memory']),'INT8 fallback used or telemetry missing')
                    if loader=='stream':require('loading it a Linear at a time' in log,'INT8 stream not used')
                    elif loader=='bf16_stream':require('BF16 tensor-by-tensor load completed' in log,'BF16 stream not used')
                    if pause and part=='initial':
                        t['paused']=verify(out,1,epochs,precision,swap,b,opt,lr,clip,accum,wd);(out/'.pause_requested').unlink(missing_ok=True)
                        cmd=build_command(model,cfgs[label],out,precision,swap,SHAPES[label][0],b,opt,lr,clip,accum,wd,epochs,t['paused']['state'],eps=eps)
                t['final']=verify(out,epochs,epochs,precision,swap,b,opt,lr,clip,accum,wd)
                t['loss']=[json.loads(x) for x in (out/'.fizgig_loss_probe.jsonl').read_text(encoding='utf-8').splitlines()]
                require([x['s'] for x in t['loss']]==list(range(1,8*epochs+1)) and all(math.isfinite(x['l']) for x in t['loss']),'Incomplete/nonfinite loss trace')
                if eps is not None:
                    import torch
                    sd=torch.load(Path(t['final']['state'])/'optimizer.pt',map_location='cpu',weights_only=True);require(sd['param_groups'][0]['eps']==eps,'Wrong AdamW epsilon');del sd
                if trace and opt=='adamw' and accum==4:
                    t['first_update_reference']=first_update(out/'initial',eps if eps is not None else 1e-8,lr,clip)
                    require(t['first_update_reference']['pass_reference'],'Clipping or AdamW first update reference mismatch')
                t['status']='PASS';return t
            except Exception:
                t['status']='FAIL';t['traceback']=traceback.format_exc();print(t['traceback'],flush=True);return t
            finally:
                # Stop scheduling after actual frozen-weight corruption or a fatal CUDA error.
                if t['status']!='PASS' and any(k in (t.get('traceback','')+t.get('failure_tail','')).lower() for k in ('frozen base mutation','frozen base or quantization scales changed','frozen base digest mismatch','device-side assert','illegal memory','internal assert','launch failure')):
                    fatal=True;r['notes'].append('Fatal integrity/device failure in '+name)
                flush();print(name+': '+t['status'],flush=True)
        core_cmd=[sys.executable,'-u',str(Path(__file__).with_name('r1_checks.py')),'--report',str(work/'core.json')]
        if not h['int8_ok']:core_cmd+=['--skip-int8']
        r['core_run']=perf.run_child(core_cmd,work/'core_console.txt',a.timeout)
        if (work/'core.json').exists():r['core']=json.loads((work/'core.json').read_text(encoding='utf-8'))
        flush()
        if r['core_run']['status']!='PASS' or r.get('core',{}).get('status')!='PASS_CORE_REFERENCES':return stop('Independent math/kernel reference failed')
        label=next((x for x in ('quartermp','halfmp','1mp') if fit(x,16,'int8' if h['int8_ok'] else 'bf16')),None);require(label,'No conservative diagnostic fit')
        pp,ss=fit(label,16,'int8' if h['int8_ok'] else 'bf16')
        # Smaller new matched control, not another repetition of the six 1 MP trials.
        # On a BF16-only host use the low-RAM loader; standard INT8 is needed for exact stream parity.
        default_loader='standard' if pp=='int8' else 'bf16_stream'
        base=trial('quarter_reference_a',label,pp,ss,trace=True,loader=default_loader,update_metrics=True)
        rep=trial('quarter_reference_b',label,pp,ss,trace=True,loader=default_loader,update_metrics=True)
        if not baseline_pass(base,rep):return stop('Required matched reference failed')
        def base_equal(*ts):return len({o['base']['sha256'] for t in ts for o in t['observations']})==1
        def paired(name,x,y):
            result=dict(weights=compare_runs(x,y),behavior=behavior(x,y),base_equal=base_equal(x,y))
            if x['trace'] and y['trace']:
                result['trace']=compare_trace(x,y);result['gradient_screen']=gradient_screen(result['trace'])
            r['comparisons'][name]=result;flush();return result
        ctrl=paired('quarter_reference',base,rep)
        if not ctrl['base_equal']:return stop('Matched reference frozen model differs')
        default_screen=ctrl['gradient_screen'] and ctrl['behavior']['screen_pass']
        if not default_screen:r['notes'].append('Default screening outside bounds; continue independent diagnostics, do not run optimizer sweep until resolved');flush()
        x,y=[Path(t['output'])/'initial' for t in (base,rep)]
        r['epsilon_replay']=epsilon_replay(x,y);flush()
        # Strict math diagnostic; unavailable strict operations are reported, not silently relaxed.
        # If strict mode is unavailable, run math without strict mode as a separate experiment.
        for mode in ('strict_math','math'):
            ma=trial(mode+'_a',label,pp,ss,mode=mode,trace=True,loader=default_loader)
            if not ma or ma['status']!='PASS':
                skip(mode+'_b','first trial did not pass')
                continue
            mb=trial(mode+'_b',label,pp,ss,mode=mode,trace=True,loader=default_loader)
            if baseline_pass(ma,mb):
                res=paired(mode,ma,mb)
                require(res['base_equal'] and base_equal(base,ma),'Attention backend changed frozen tensors')
                # Keep default production numerical mode for sweeps, regardless of diagnostic result.
                r['notes'].append(mode+' diagnostic completed; final weight similarity is descriptive')
                if mode=='strict_math':break
        # Prior reference profiling actually used unmasked flash attention at batch one.
        # Explicitly force flash, then one other supported native backend if present.
        available=[(v['repeat']['relative_l2'],k) for k,v in r['core']['attention'].items() if k in ('CUDNN_ATTENTION','EFFICIENT_ATTENTION') and v.get('status')=='PASS' and v.get('reference_pass')]
        modes=[]
        if r['core']['attention'].get('FLASH_ATTENTION',{}).get('status')=='PASS':modes.append('flash')
        else:skip('flash_pair','unmasked flash attention probe unavailable')
        if available:modes.append('cudnn' if max(available)[1]=='CUDNN_ATTENTION' else 'efficient')
        for mode in modes:
            aa=trial(mode+'_a',label,pp,ss,mode=mode,trace=True,loader=default_loader);ab=trial(mode+'_b',label,pp,ss,mode=mode,trace=True,loader=default_loader) if aa and aa['status']=='PASS' else None
            if baseline_pass(aa,ab):
                res=paired(mode,aa,ab);require(res['base_equal'] and base_equal(base,aa),'Attention backend changed frozen tensors')
        stream_screen=True
        if pp=='int8':
            wa=trial('weight_only_a',label,pp,ss,mode='weight_only',trace=True);wb=trial('weight_only_b',label,pp,ss,mode='weight_only',trace=True) if wa and wa['status']=='PASS' else None
            if baseline_pass(wa,wb):
                res=paired('weight_only',wa,wb);require(res['base_equal'] and base_equal(base,wa),'Weight-only changed frozen weights/scales')
                r['comparisons']['w8a8_vs_weight_only_first_window']=compare_trace(base,wa);flush()
            # Exact loaded weights/scales and exact restore hooks are independent of final trajectory.
            stream=trial('stream_int8_resume',label,pp,ss,loader='stream',pause=True,update_metrics=True)
            if not stream or stream['status']!='PASS':return stop('INT8 streaming or exact checkpoint restoration failed')
            if not base_equal(base,stream):return stop('Streamed INT8 frozen tensors/scales differ from standard loading')
            sc=paired('stream_int8_resume',base,stream)
            stream_screen=sc['behavior']['screen_pass']
            if not stream_screen:r['notes'].append('Exact streaming parity passed but resumed behavior is outside provisional screen');flush()
        else:skip('stream_int8_resume','INT8 not qualified on this hardware')
        # BF16 low-RAM reader compared to independent raw file oracle; two same-mode traces.
        bf=fit(label,16,'bf16',ss) or fit(label,16,'bf16')
        if bf:
            ram=perf.ram_sample()
            if ram and ram['available_gib']<13 and bf[1]>0:skip('bf16_pair','less than 13 GiB available RAM for swapped BF16')
            else:
                ba=trial('stream_bf16_a',label,*bf,loader='bf16_stream',trace=True);bb=trial('stream_bf16_b',label,*bf,loader='bf16_stream',trace=True) if ba and ba['status']=='PASS' else None
                if ba and ba['status']=='PASS':
                    direct=file_bf16_hash(model);observed=json.loads((Path(ba['output'])/'initial'/'base_initial.json').read_text(encoding='utf-8'));r['comparisons']['stream_bf16_oracle']=hash_summary(observed,direct);flush()
                    if not r['comparisons']['stream_bf16_oracle']['match']:return stop('Streamed BF16 differs from raw checkpoint oracle')
                if baseline_pass(ba,bb):
                    res=paired('bf16_repeat',ba,bb);require(res['base_equal'],'BF16 frozen digest changed')
                    if pp=='int8':r['comparisons']['int8_vs_bf16_first_window']=compare_trace(base,ba);flush()
        else:skip('bf16_pair','no conservative BF16 fit')
        # A diagnostic trial failure is not proof that a backend is unsupported. Stop on
        # correctness exceptions; ordinary optional kernel errors remain in the report.
        if halt:return stop('Resource guard during backend qualification')
        if any(any(k.lower() in (t.get('traceback','')+t.get('failure_tail','')).lower() for k in ('reference mismatch','Frozen base mutation','Frozen base or quantization scales changed','Frozen base digest mismatch','Restored optimizer','Resume raw weights differ','Rotation accuracy','Nonfinite','device-side assert','illegal memory','internal assert','launch failure')) for t in r['trials'] if t['status']!='PASS'):return stop('Explicit correctness failure in a diagnostic trial')
        if not default_screen or not stream_screen:return stop('Default gradient/behavior or streamed resume behavior outside revised screen; independent diagnostics included')
        r['notes'].append('Default math references and gradient/behavior screens passed; exact final weights are not required. This does not establish a unique nondeterminism cause or statistical equivalence.');flush()
        src=Path(base['output'])/'initial'/'first_postclip_gradient.safetensors'
        replay=perf.run_child([sys.executable,'-u',str(Path(__file__).with_name('dynamics_replay.py')),'--gradient',str(src),'--report',str(work/'replay.json')],work/'replay_console.txt',a.timeout)
        r['replay_run']=replay
        if (work/'replay.json').exists():r['replay']=json.loads((work/'replay.json').read_text(encoding='utf-8'))
        flush()
        if replay['status']=='RESOURCE_LIMIT':halt=True;return stop('Optimizer replay resource guard')
        replay_ok={t['name'] for t in r.get('replay',{}).get('trials',[]) if t['status']=='PASS'}
        if 'adamw' not in replay_ok:return stop('AdamW replay failed')
        anchor=trial('sweep_adamw_resume',label,pp,ss,loader=default_loader,pause=True,update_metrics=True)
        if not anchor or anchor['status']!='PASS':return stop('AdamW exact resume check failed')
        resume=paired('sweep_resume_control',base,anchor)
        if not resume['base_equal'] or not resume['behavior']['screen_pass']:return stop('AdamW resume behavior outside screen')
        for opt in ('muon','adafactor','adamw8bit'):
            if opt!='adamw8bit' and opt not in replay_ok:skip(opt,'optimizer replay did not pass');continue
            f=fit(label,16,pp,ss,opt)
            if not f:skip(opt,'extra optimizer workspace guard');continue
            t=trial('sweep_'+opt,label,*f,opt=opt,loader=default_loader,pause=True,update_metrics=True)
            if t and t['status']=='PASS':
                u=trial('sweep_'+opt+'_repeat',label,*f,opt=opt,loader=default_loader,pause=True,update_metrics=True)
                if baseline_pass(t,u):
                    stat=paired(opt+'_repeat',t,u);r.setdefault('optimizer_screen',{})[opt]=bool(stat['base_equal'] and stat['behavior']['screen_pass'])
                else:r.setdefault('optimizer_screen',{})[opt]=False
                r['comparisons'][opt+'_vs_adamw']=compare_runs(anchor,t);r['comparisons'][opt+'_vs_adamw'].pop('screen_pass');flush()
        if not a.quick:
            for name,kwargs in [('eps_1e6',dict(eps=1e-6,trace=True)),('eps_1e5',dict(eps=1e-5,trace=True)),('lr_1e5',dict(lr=1e-5)),('lr_1e4',dict(lr=1e-4)),('lr_3e4',dict(lr=3e-4)),('clip_off',dict(clip=0.)),('clip_5',dict(clip=5.)),('wd_0',dict(wd=0.)),('wd_0p1',dict(wd=.1)),('accum_1',dict(accum=1)),('accum_8',dict(accum=8))]:
                t=trial(name,label,pp,ss,loader=default_loader,update_metrics=True,**kwargs)
                if t and t['status']=='PASS':r['comparisons'][name+'_vs_adamw']=compare_runs(base,t);r['comparisons'][name+'_vs_adamw'].pop('screen_pass');flush()
            target=next((x for x in ('1mp','halfmp',label) if fit(x,16,pp)),label)
            for b in (8,16,32,64):
                f=fit(target,b,pp)
                if f:trial('block_'+str(b),target,*f,b=b,loader=default_loader,update_metrics=True)
                else:skip('block_'+str(b),'no conservative fit at target resolution')
        if fatal:return stop('Fatal integrity/device failure during sweep')
        r['optional_failures']=[dict(name=t['name'],status=t['status']) for t in r['trials'] if t['status']!='PASS'];r['status']='PARTIAL_RESOURCE_LIMIT' if halt else 'PASS_GATE4B3R1_MEASUREMENTS';return 1 if halt else 0
    except BaseException:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True);return 1
    finally:
        flush()
        with zipfile.ZipFile(rp.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(rp,rp.name)
            for log in sorted(work.rglob('*console.txt')):z.write(log,log.relative_to(work).as_posix())
            for name in ('core.json','replay.json'):
                if (work/name).exists():z.write(work/name,name)
        print(r['status']+' — upload '+str(rp.with_suffix('.zip')),flush=True)

if __name__=='__main__':raise SystemExit(main())
