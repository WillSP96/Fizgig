"""Portable OFTv2 measurements. All experimental modes are subprocess-only."""
from __future__ import annotations
import argparse,json,math,os,re,shutil,subprocess,sys,time,traceback,zipfile
from pathlib import Path
import gate_perf as perf
import gate_compile as gc
from fizgig.oftv2 import planner,hardware


def selected_gpu(hw):
    try:
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.free,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5,stderr=subprocess.DEVNULL).splitlines()
        return select_row(rows,hw['uuid'])
    except (OSError,subprocess.SubprocessError,ValueError):return None


def select_row(rows,uuid):
    def norm(s):return s.strip().lower().removeprefix('gpu-').replace('-','')
    parsed=[x.split(',') for x in rows if x.strip()]
    matches=[x for x in parsed if len(x)==4 and uuid and norm(x[0])==norm(uuid)]
    if not matches and len(parsed)==1 and not uuid and len(parsed[0])==4:matches=parsed
    if len(matches)!=1:return None
    _,used,free,total=matches[0]
    return dict(used_gib=float(used)/1024,free_gib=float(free)/1024,total_gib=float(total)/1024)


def probe():
    code="import sys; sys.path.insert(0,sys.argv[1]); import json,torch; from fizgig.oftv2.hardware import fingerprint,probe_int8; h=fingerprint(); ok,why=probe_int8() if h['native_bf16'] else (False,'no native BF16'); print('PORTABLE_HW '+json.dumps(dict(fingerprint=h,int8_ok=ok,reason=why,free_gib=torch.cuda.mem_get_info()[0]/2**30)))"
    env={**os.environ,'PYTHONPATH':str(perf.ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH','')}
    result=subprocess.run([sys.executable,'-c',code,str(perf.ROOT/'src')],env=env,cwd=perf.ROOT,capture_output=True,text=True,timeout=180)
    if result.returncode:raise RuntimeError('Hardware probe failed: '+result.stderr[-4000:])
    return json.loads(next(x.removeprefix('PORTABLE_HW ') for x in result.stdout.splitlines() if x.startswith('PORTABLE_HW ')))


def wrap(cmd,mode):
    if mode=='rotation_compile':return gc.compile_command(cmd)
    return [*cmd[:2],str(Path(__file__).with_name('portable_probe.py')),'--mode',mode,'--train-script',cmd[2],'--',*cmd[3:]] if mode!='eager' else cmd


def profile_record(t):
    if t['status']!='PASS' or t['mode']!='eager':return None
    m=t['metrics'];g=t['runs'][0]['initial_gpu'];samples=[s['gpu']['free_gib'] for s in t['runs'][0]['samples'] if s['gpu']]
    if not g or not samples or min(samples)<.35 or (m['minimum_available_ram_gib'] or 0)<2.5:return None
    if any(x.get('int8_fallback_calls',-1)!=0 for x in m['epoch_memory']):return None
    if m['peak_reserved_gib'] is None:return None
    s=t['final']['settings']
    return dict(precision=s['precision'],swap=s['swap'],status='HEADROOM_PASS',demand_gib=max(m['peak_reserved_gib']+.30,g['free_gib']-min(samples)+.15),seconds_per_step=m['epochs'][-1]['seconds_per_microbatch'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--max-trials',type=int,default=12);p.add_argument('--skip-profile',action='store_true');p.add_argument('--skip-stream',action='store_true');p.add_argument('--skip-compile',action='store_true');p.add_argument('--allow-marginal-2mp',action='store_true');a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4b2_portable_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r=dict(schema=1,status='RUNNING',workspace=str(work),trials=[],skips=[],comparisons={});groups={};profile_path=rp.with_name(rp.stem+'_profile.json')
    def flush():perf.write_json(rp,r)
    def skip(name,why):r['skips'].append(dict(name=name,reason=why));flush();print('SKIP '+name+': '+why,flush=True)
    try:
        perf.require(a.model.is_file() and a.timeout>0 and a.max_trials>=2 and shutil.disk_usage(work).free/perf.GIB>=8,'Need model, positive timeout, at least two trials and 8 GiB disk')
        os.environ.pop('FIZGIG_OFTV2_PROFILE',None)
        perf.require(not os.environ.get('FIZGIG_SIM_VRAM_GB'),'Disable simulated VRAM for qualification')
        h=probe();r['hardware']=h;hw=h['fingerprint'];perf.gpu_sample=lambda:selected_gpu(hw)
        card=hw['total_bytes']/perf.GIB;model=a.model.resolve();flush()
        def free():
            g=perf.gpu_sample();return min(h['free_gib'],g['free_gib']) if g else h['free_gib']
        def fit(shapes,precision='auto',swap=-1):
            try:
                fits=planner.candidates(precision,swap,max(w*h/1e6 for w,h in shapes),16,free(),card,native_bf16=hw['native_bf16'],int8_ok=h['int8_ok'])
                return fits[0][:2] if fits else None
            except ValueError:return None
        sizes={'1mp':((1024,1024),(768,1344)),'halfmp':((704,704),(512,960)),'quartermp':((512,512),(384,640)),'2mp':((1408,1408),(1024,1920)),'1p5mp':((1216,1216),(896,1664))}
        cfgs={};halt=False
        def trial(name,label,precision,swap,mode='eager',auto=False,ema=True):
            nonlocal halt
            if halt or len(r['trials'])>=a.max_trials:skip(name,'resource stop or trial budget');return None
            ram=perf.ram_sample();
            if ram and ram['available_gib']<4:halt=True;skip(name,'less than 4 GiB free system RAM');return None
            if shutil.disk_usage(work).free/perf.GIB<1.5:halt=True;skip(name,'disk space guard');return None
            shapes=sizes[label];w,hh=shapes[0];out=work/name;out.mkdir();t=dict(name=name,label=label,mode=mode,status='RUNNING',runs=[],shapes=shapes);r['trials'].append(t);flush()
            print('\n--- '+name+' ---',flush=True)
            try:
                if label not in cfgs:cfgs[label]=gc.mixed_fixture(work/('dataset_'+label),*shapes)
                cmd=perf.command(model,cfgs[label],out,swap,w,hh,ema=ema)
                cmd[cmd.index('--precision')+1]=precision
                if auto:cmd=gc.auto_command(cmd)
                res=perf.run_child(wrap(cmd,mode),out/'train_console.txt',a.timeout);t['runs'].append(res);t['metrics']=perf.memory_metrics(res)
                if res['status']!='PASS':
                    t['status']=res['status'];halt=res['status']=='RESOURCE_LIMIT';return t
                meta=json.loads((out/'probe-000002-state'/'training_state.json').read_text(encoding='utf-8'))['oftv2']['settings'];actual=(meta['precision'],meta['swap'])
                perf.require(auto or actual==(precision,swap),'Explicit plan changed')
                t['final']=perf.verify_state(out,2,8,'adamw',1e-8,actual[1],ema,actual[0]);m=t['metrics'];perf.require(len(m['epochs'])==len(m['epoch_memory'])==2,'Missing epoch metrics')
                t['loss']=[json.loads(line) for line in (out/'.fizgig_loss_probe.jsonl').read_text(encoding='utf-8').splitlines()];perf.require([x['s'] for x in t['loss']]==list(range(1,17)) and all(math.isfinite(x['l']) for x in t['loss']),'Invalid loss trace')
                log=Path(res['log']).read_text(encoding='utf-8',errors='replace');t['diagnostics']=[line for line in log.splitlines() if '[OFTv2 portable' in line or '[OFTv2 compile' in line or '[OFTv2] memory plan:' in line]
                if mode=='profile':perf.require(any('[OFTv2 portable profile]' in x for x in t['diagnostics']),'No profiler events')
                if mode=='stream':perf.require('loading it a Linear at a time' in log,'Actual streaming loader did not run')
                if mode=='full_compile':perf.require(any('[OFTv2 portable compiler]' in x for x in t['diagnostics']),'No compiler counters')
                t['status']='PASS';record=profile_record(t)
                if record:
                    scope=hardware.scope(model,shapes,16,'adamw',.98 if ema else 0);key=json.dumps(scope,sort_keys=True);g=groups.setdefault(key,dict(scope=scope,candidates={}));pair=(actual[0],actual[1]);old=g['candidates'].get(pair)
                    if old:record.update(demand_gib=max(old['demand_gib'],record['demand_gib']),seconds_per_step=max(old['seconds_per_step'],record['seconds_per_step']))
                    g['candidates'][pair]=record
                return t
            except Exception:
                t['status']='FAIL';t['traceback']=traceback.format_exc();return t
            finally:flush();print(name+': '+t['status'],flush=True)
        label=next((x for x in ('1mp','halfmp','quartermp') if fit(sizes[x])),None);perf.require(label,'No safe supported low-resolution configuration')
        pp,ss=fit(sizes[label]);base=trial('baseline_auto',label,pp,ss,auto=True);perf.require(base and base['status']=='PASS','Auto baseline failed')
        ss=base['final']['settings']['swap'];pp=base['final']['settings']['precision'];rep=trial('baseline_repeat',label,pp,ss);perf.require(rep and rep['status']=='PASS','Eager repeat failed');r['comparisons']['eager_repeat']=gc.compare(base,rep);flush()
        for high in ('2mp','1p5mp'):
            f=fit(sizes[high]);
            if f:trial('higher_auto',high,*f,auto=True,ema=False);break
            skip(high,'conservative Auto estimate does not fit')
        if a.allow_marginal_2mp and not fit(sizes['2mp']) and h['int8_ok'] and free()>=6.85 and 7.5<=card<=10:trial('explicit_marginal_2mp','2mp','int8',40,ema=False)
        # Earlier 8 GiB measurements found little benefit from reducing swaps.
        # On other memory tiers measure one additional placement, if it fits.
        if card>10:
            alt_swap=ss-8 if ss>=8 else min(40,ss+8)
            if fit(sizes[label],pp,alt_swap):trial('alternate_swap',label,pp,alt_swap)
            else:skip('alternate_swap','alternate placement does not fit')
        other='bf16' if pp=='int8' else 'int8';f=fit(sizes[label],other,ss) or fit(sizes[label],other)
        if f:trial('alternate_precision',label,*f)
        else:skip('alternate_precision','no safe alternate precision estimate')
        if not a.skip_profile:trial('operation_profile',label,pp,ss,'profile')
        if not a.skip_stream:
            sf=fit(sizes[label],'int8',ss) or fit(sizes[label],'int8')
            if sf:
                t=trial('stream_load',label,*sf,'stream')
                if t and t['status']=='PASS' and sf==(pp,ss):r['comparisons']['stream_load']=gc.compare(base,t);flush()
            else:skip('stream_load','no safe INT8 configuration')
        if not a.skip_compile and not halt:
            try:
                micro=perf.run_child([sys.executable,'-u',str(Path(__file__).with_name('compile_probe.py')),'--micro'],work/'compile_micro_console.txt',a.timeout);r['compile_micro']=micro;flush()
                if micro['status']=='RESOURCE_LIMIT':halt=True
                if micro['status']=='PASS':
                    t=trial('rotation_compile',label,pp,ss,'rotation_compile')
                    if t and t['status']=='PASS':
                        r['comparisons']['rotation_compile']=gc.compare(base,t)
                        r['comparisons']['rotation_compile_vs_repeat']=gc.compare(rep,t);flush()
                else:skip('rotation_compile','isolated compiler micro-test did not pass')
            except Exception:
                r['compile_micro_error']=traceback.format_exc();skip('rotation_compile','isolated compiler experiment failed')
        mp=max(w*h/1e6 for w,h in sizes[label]);resident=fit(sizes[label],pp,0)
        if resident and perf.gpu_sample() is not None:
            rb=base if ss==0 else trial('resident_eager',label,*resident)
            if rb and rb['status']=='PASS':
                for mode,extra in [('partial6',6*mp+1),('off',42*mp+2),('full_compile',2.)]:
                    if mode=='full_compile' and a.skip_compile:continue
                    if planner.estimate(pp,0,mp,16)+planner.safety_margin(card,pp,mp,16)+extra>free():skip(mode,'conservative experimental memory guard');continue
                    t=trial(mode,label,pp,0,mode)
                    if t and t['status']=='PASS':r['comparisons'][mode]=gc.compare(rb,t);flush()
        else:skip('resident_checkpoint_compile','resident configuration cannot fit or device-wide telemetry is unavailable')
        perf.write_json(profile_path,dict(schema=1,fingerprint=hw,groups=[dict(scope=g['scope'],candidates=list(g['candidates'].values())) for g in groups.values()]));r['profile']=str(profile_path)
        r['status']='PARTIAL_RESOURCE_LIMIT' if halt else 'PASS_GATE4B2_PORTABLE_MEASUREMENTS';return 1 if halt else 0
    except BaseException:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True);return 1
    finally:
        flush()
        with zipfile.ZipFile(rp.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(rp,rp.name)
            if profile_path.exists():z.write(profile_path,profile_path.name)
            for log in sorted(work.rglob('*console.txt')):z.write(log,log.relative_to(work).as_posix())
        print(r['status']+' — upload '+str(rp.with_suffix('.zip')),flush=True)

if __name__=='__main__':raise SystemExit(main())
