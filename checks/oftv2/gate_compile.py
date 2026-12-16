"""Gate 4B2: real trainer Auto planner + optional rotation-only Inductor experiment.
Isolated synthetic fixtures; production full-block compile stays disabled.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
import zipfile
import gate_perf as perf


def auto_command(cmd):
    cmd=list(cmd)
    cmd[cmd.index('--precision')+1]='auto'
    cmd[cmd.index('--blocks_to_swap')+1]='-1'
    return cmd


def compile_command(cmd):
    # perf.command yields python -u script ...; retain actual trainer entry point and flags.
    return [*cmd[:2],str(Path(__file__).with_name('compile_probe.py')),'--train-script',cmd[2],'--',*cmd[3:]]


def mixed_config_text(root, square, rectangle):
    w,h=square
    text=f'[general]\nresolution = [{w}, {h}]\ncaption_extension = ".txt"\nbatch_size = 1\nnum_repeats = 1\nenable_bucket = false\n'
    for folder,shape,prefix in [(root,square,'square/'),(root/'rectangle',rectangle,'rect/')]:
        w,h=shape
        text+=(f'[[datasets]]\nresolution = [{w}, {h}]\n'
               f'image_directory = {json.dumps((folder/"images").as_posix())}\n'
               f'cache_directory = {json.dumps((folder/"cache").as_posix())}\n'
               f'item_prefix = {json.dumps(prefix)}\n')
    return text


def mixed_fixture(root,square,rectangle):
    from fizgig.dataset.config import BlueprintGenerator,ConfigSanitizer,generate_dataset_group_by_blueprint,load_user_config
    from fizgig.families.moss_image import MOSS_IMAGE
    cfg=perf.fixture(root,*square,4)
    perf.fixture(root/'rectangle',*rectangle,4)
    cfg.write_text(mixed_config_text(root,square,rectangle),encoding='utf-8')
    bp=BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(str(cfg)),argparse.Namespace(),architecture=MOSS_IMAGE.arch_id)
    group=generate_dataset_group_by_blueprint(bp.dataset_group,training=True)
    sizes={tuple(k[-2:]) for ds in group.datasets for k in ds.batch_manager.bucket_resos}
    perf.require(sizes=={square,rectangle} and group.num_train_items==8 and len(group)==8,
                 f'Mixed fixture preflight mismatch: {sizes}, {group.num_train_items}, {len(group)}')
    return cfg

def compare(eager,compiled):
    import torch
    from safetensors.torch import load_file
    a=load_file(eager['final']['export']);b=load_file(compiled['final']['export'])
    perf.require(set(a)==set(b),'Compiled export keys differ')
    dot=aa=bb=dd=0.
    for k in a:
        x,y=a[k].double(),b[k].double()
        perf.require(x.shape==y.shape and torch.isfinite(y).all(),'Invalid compiled export')
        dot+=(x*y).sum().item();aa+=x.square().sum().item();bb+=y.square().sum().item();dd+=(x-y).square().sum().item()
    perf.require(aa>0 and bb>0,'No updates in comparison')
    cos=dot/math.sqrt(aa*bb);rel=math.sqrt(dd/aa)
    losses=[abs(x['l']-y['l'])/max(abs(x['l']),1e-6) for x,y in zip(eager['loss'],compiled['loss'])]
    perf.require(len(losses)==len(eager['loss'])==len(compiled['loss']),'Loss trace length differs')
    e,c=eager['metrics'],compiled['metrics']; et=e['epochs'][-1]['seconds_per_microbatch'];ct=c['epochs'][-1]['seconds_per_microbatch']
    peak=c['peak_reserved_gib'];gpu=compiled['runs'][0]['initial_gpu'];used=c['sampled_device_used_gib']
    # Strict promotion candidate criteria; actual enablement requires subsequent review.
    parity=cos>=.98 and rel<=.20 and max(losses)<=.05 and compiled['final']['rotation']['orthogonality_error']['max']<=1e-4
    speedup=1-ct/et
    memory_ok=(gpu is not None and used is not None and gpu['total_gib']-used>=.35
               and peak<=e['peak_reserved_gib']+.25 and c['minimum_available_ram_gib'] is not None
               and c['minimum_available_ram_gib']>=2.5)
    return {'weight_cosine':cos,'weight_relative_error':rel,'max_relative_loss_error':max(losses),
            'steady_speed_improvement_fraction':speedup,'peak_reserved_delta_gib':peak-e['peak_reserved_gib'],
            'wall_time_delta_seconds':compiled['runs'][0]['seconds']-eager['runs'][0]['seconds'],
            'parity_pass':parity,'memory_pass':memory_ok,'candidate':parity and memory_ok and speedup>=.03}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--timeout',type=int,default=1200);p.add_argument('--skip-compile',action='store_true');a=p.parse_args()
    report_path=a.report.resolve();report_path.parent.mkdir(parents=True,exist_ok=True)
    work=report_path.parent/('gate4b2_run_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r={'schema':1,'status':'RUNNING','workspace':str(work),'trials':[],'comparisons':{},'compile_status':'NOT_RUN'}
    def flush(): perf.write_json(report_path,r)
    try:
        import torch
        from fizgig.oftv2.planner import plan
        torch.set_num_threads(2)
        perf.require(torch.cuda.is_available() and a.model.is_file(),'CUDA or model unavailable')
        perf.require(a.timeout>0 and shutil.disk_usage(work).free/perf.GIB>4,'Need positive timeout and 4 GiB free disk')
        r.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),gpu_initial=perf.gpu_sample(),ram_initial=perf.ram_sample())
        r['planner_examples']={str(mp):plan('auto',-1,mp,16,6.94,8) for mp in (.984,1.048576,1.982464,2.0)};flush()
        model=a.model.resolve()
        cases=[('1mp',1024,1024,36,True),('2mp',1408,1408,40,False)]
        rectangles={'1mp':(768,1344),'2mp':(1024,1920)}
        configs={label:mixed_fixture(work/f'dataset_{label}',(w,h),rectangles[label]) for label,w,h,swap,ema in cases}
        r['fixture_preflight']={'status':'PASS','shapes':{label:[[w,h],list(rectangles[label])] for label,w,h,swap,ema in cases},'images_per_shape':4};flush()
        def trial(case,compiled=False):
            label,w,h,swap,ema=case; name=label+('_compiled' if compiled else '_auto_eager');out=work/name;out.mkdir()
            t={'name':name,'status':'RUNNING','runs':[],'compiled':compiled};r['trials'].append(t);flush()
            print('\n--- '+name+' ---',flush=True)
            try:
                ram=perf.ram_sample();perf.require(ram is None or ram['available_gib']>=4,'Less than 4 GiB available system RAM')
                cmd=perf.command(model,configs[label],out,swap,w,h,ema=ema)
                # Eager tests actual Auto selection. Compiled trial pins same resolved settings.
                cmd=compile_command(cmd) if compiled else auto_command(cmd)
                res=perf.run_child(cmd,out/'train_console.txt',a.timeout);t['runs'].append(res);t['metrics']=perf.memory_metrics(res);flush()
                if res['status']!='PASS': t['status']=res['status'];return t
                perf.require(len(t['metrics']['epochs'])==len(t['metrics']['epoch_memory'])==perf.EPOCHS,'Missing epoch metrics')
                t['final']=perf.verify_state(out,perf.EPOCHS,8,'adamw',1e-8,swap,ema)
                perf.require(t['final']['settings']['steps_per_epoch']==8,'Mixed fixture step count mismatch')
                t['loss']=[json.loads(line) for line in (out/'.fizgig_loss_probe.jsonl').read_text(encoding='utf-8').splitlines()]
                perf.require([x['s'] for x in t['loss']]==list(range(1,17)) and all(math.isfinite(x['l']) for x in t['loss']),'Invalid loss trace')
                log=Path(res['log']).read_text(encoding='utf-8',errors='replace')
                if compiled:
                    graphs=re.findall(r'\[OFTv2 compile graphs\] (\{[^\n]+\})',log)
                    perf.require(len(graphs)==1,'Missing compiler graph counter')
                    t['graphs']=json.loads(graphs[0])['graphs'];perf.require(1<=t['graphs']<=4,'Unexpected graph count')
                else:
                    t['memory_plan_lines']=[line for line in log.splitlines() if '[OFTv2] memory plan:' in line]
                    perf.require(len(t['memory_plan_lines'])==1,'Missing Auto plan')
                t['status']='PASS';return t
            except Exception:
                t['status']='FAIL';t['traceback']=traceback.format_exc();return t
            finally: flush();print(name+': '+t['status'],flush=True)
        baselines={}
        for case in cases:
            t=trial(case);baselines[case[0]]=t
            perf.require(t['status']=='PASS',case[0]+' Auto trainer failed; see trial log')
        r['planner_status']='PASS';flush()
        if a.skip_compile:
            r['compile_status']='SKIPPED_BY_USER'
        else:
            try:
                res=perf.run_child([sys.executable,'-u',str(Path(__file__).with_name('compile_probe.py')),'--micro'],work/'compile_micro_console.txt',a.timeout)
                r['micro']=res;flush()
                if res['status']!='PASS': r['compile_status']='MICRO_NOT_QUALIFIED'
                else:
                    log=Path(res['log']).read_text(encoding='utf-8',errors='replace')
                    matches=re.findall(r'\[OFTv2 compile micro\] (\{[^\n]+\})',log)
                    perf.require(len(matches)==1,'Missing compiler micro result');r['micro_result']=json.loads(matches[0]);flush()
                    for case in cases:
                        label=case[0]
                        if label=='2mp' and not r['comparisons'].get('1mp',{}).get('candidate'):
                            r['compile_2mp_skip']='1 MP did not meet parity, memory and speed criteria';break
                        t=trial(case,True)
                        if t['status']!='PASS': r['compile_status']=label+'_NOT_QUALIFIED';break
                        r['comparisons'][label]=compare(baselines[label],t);flush()
                    else: r['compile_status']='CANDIDATE_BOTH' if all(c['candidate'] for c in r['comparisons'].values()) else 'NOT_QUALIFIED'
                    if r['compile_status']=='NOT_RUN':r['compile_status']='NOT_QUALIFIED'
            except Exception:
                r['compile_status']='NOT_QUALIFIED';r['compile_traceback']=traceback.format_exc()
        # Optional compiler failure is not a planner/MVP failure. No production compilation is enabled.
        r['status']='PASS_GATE4B2_MEASUREMENTS';return 0
    except BaseException:
        r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True);return 1
    finally:
        flush();print(r['status']+' — '+str(report_path),flush=True)
        with zipfile.ZipFile(report_path.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(report_path,report_path.name)
            for log in sorted(work.rglob('*console.txt')): z.write(log,log.relative_to(work).as_posix())
        print('Upload report bundle: '+str(report_path.with_suffix('.zip')),flush=True)


if __name__=='__main__':
    raise SystemExit('Superseded by checks/oftv2/gate_portable.py; old Auto policy assertions no longer apply.')
