"""Gate 4D: real exported OFTv2 adapters on the installed native ComfyUI inference paths."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(HERE)]
os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT/'src'),str(HERE)));os.environ['PYTHONSAFEPATH']='1'
import gate_perf as perf

def file(p):
    p=Path(p).resolve(strict=True)
    if not p.is_file(): raise ValueError(f'Expected file: {p}')
    return p

def from_prior(path):
    r=json.loads(path.read_text(encoding='utf-8-sig'))
    if r['status']!='PASS_GATE4C_MEASUREMENTS': raise ValueError('Prior qualification did not pass')
    t=next(t for t in r['trials'] if t['name']=='actual_cache_preview_resume' and t['status']=='PASS')
    m=r['models'];f=t['final']
    paths={k:file(m[k]['path']) for k in ('base','vae','text_encoder')}
    for k,p in paths.items():
        st=p.stat()
        if (st.st_size,st.st_mtime_ns)!=(m[k]['size'],m[k]['mtime_ns']): raise ValueError(f'Changed prior checkpoint: {p}')
    return {**paths,'raw':file(f['export']),'ema':file(f['ema_export'])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior-report','convrot','comfy-root','comfy-python','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--extension',type=Path);p.add_argument('--force-bf16',action='store_true');p.add_argument('--size',type=int,default=512);p.add_argument('--steps',type=int,default=24);p.add_argument('--timeout',type=int,default=7200);a=p.parse_args()
    report=a.report.resolve();report.parent.mkdir(parents=True,exist_ok=True);work=report.parent/('gate4d_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r={'schema':1,'status':'RUNNING','workspace':str(work),'trials':[],'manual_swarmui':'PENDING'}
    def flush():perf.write_json(report,r)
    flush()
    try:
        if not (256<=a.size<=1024 and a.size%32==0 and 4<=a.steps<=50 and 120<=a.timeout<=14400): raise ValueError('Invalid bounded experiment size, steps or timeout')
        paths=from_prior(a.prior_report);convrot=file(a.convrot);cp=file(a.comfy_python);cr=a.comfy_root.resolve(strict=True);ext=(a.extension or cr/'custom_nodes/ComfyUI-OFTv2').resolve(strict=True)
        if not (cr/'comfy/lora.py').is_file() or not (ext/'__init__.py').is_file(): raise ValueError('Invalid ComfyUI or OFTv2 extension path')
        if convrot==paths['base']: raise ValueError('ConvRot checkpoint must differ from BF16 training source')
        r['models']={k:str(v) for k,v in {**paths,'convrot':convrot}.items()};r['comfy_root']=str(cr);r['extension']=str(ext);flush()
        # Repeat the previously qualified independent reference, using the installed extension revision.
        log=work/'reference_console.txt';ref=work/'reference.json'
        try:
            result=perf.run_child([str(cp),'-P','-u',str(HERE/'gate_comfy.py'),'--comfy-root',str(cr),'--extension',str(ext),'--report',str(ref)],log,600)
            r['reference_run']=result
            if ref.is_file():r['reference']=json.loads(ref.read_text(encoding='utf-8'))
        except Exception:r['reference_run']={'status':'FAIL','traceback':traceback.format_exc()}
        flush()
        if r['reference_run']['status']!='PASS':raise RuntimeError('Installed extension failed basic CPU reference; not starting full GPU renders')
        def ready(min_ram):
            for attempt in range(31):
                ram=perf.ram_sample();gpu=perf.gpu_sample()
                if ram and gpu and ram['available_gib']>=min_ram and gpu['free_gib']>=5:return True
                if attempt<30:time.sleep(2)
            return False
        conditioning=work/'conditioning.pt'
        def phase(label,base,out,kind):
            cmd=[str(cp),'-P','-u',str(HERE/'gate4d_child.py'),'--comfy-root',str(cr),'--extension',str(ext),'--base',str(base),'--vae',str(paths['vae']),'--text-encoder',str(paths['text_encoder']),'--raw',str(paths['raw']),'--ema',str(paths['ema']),'--out',str(out),'--size',str(a.size),'--steps',str(a.steps),'--phase',kind,'--conditioning',str(conditioning)]
            print(f'{label}: {kind}',flush=True)
            try:return perf.run_child(cmd,out/(kind+'_console.txt'),a.timeout)
            except TimeoutError:return {'status':'RESOURCE_LIMIT','reason':'Bounded subprocess timeout','traceback':traceback.format_exc()}
        enc=work/'encode';enc.mkdir()
        r['encoding']=phase('shared',convrot,enc,'encode') if ready(8) else {'status':'RESOURCE_LIMIT','reason':'Insufficient free resources'}
        if r['encoding']['status']=='PASS' and (not conditioning.is_file() or json.loads((enc/'encode.json').read_text(encoding='utf-8'))['status']!='PASS_ENCODE'):r['encoding']['status']='FAIL'
        flush()
        for label,base in [('convrot',convrot),('bf16',paths['base'])]:
            out=work/label;out.mkdir();entry={'name':label,'status':'RUNNING','phases':{}};r['trials'].append(entry);flush()
            if r['encoding']['status']!='PASS':entry.update(status=r['encoding']['status'],reason='Shared encoding did not pass');flush();continue
            minimum=max(8,base.stat().st_size/2**30+4) if label=='bf16' and not a.force_bf16 else 8
            if not ready(minimum):entry.update(status='RESOURCE_LIMIT',reason=f'Insufficient resources after 60s recovery; requires {minimum:.2f} GiB RAM and 5 GiB VRAM');flush();continue
            for kind in ('sample','decode'):
                if kind=='decode' and not ready(8):entry.update(status='RESOURCE_LIMIT',reason='Resources did not recover before decode');break
                entry['phases'][kind]=phase(label,base,out,kind);entry['status']=entry['phases'][kind]['status']
                if (out/'result.json').is_file():entry['result']=json.loads((out/'result.json').read_text(encoding='utf-8'))
                expected='PASS_SAMPLE' if kind=='sample' else 'PASS_INFERENCE_PATH'
                if entry['status']=='PASS' and entry.get('result',{}).get('status')!=expected:entry['status']='FAIL'
                flush()
                if entry['status']!='PASS':break
            flush();print(label+': '+entry['status'],flush=True)
        statuses=[t['status'] for t in r['trials']]
        r['status']='PASS_GATE4D_MEASUREMENTS' if statuses==['PASS','PASS'] else 'PASS_GATE4D_CONVROT_BF16_DEFERRED' if statuses[0]=='PASS' and statuses[1] in ('OOM','RESOURCE_LIMIT') else 'PARTIAL_RESOURCE_LIMIT' if all(s in ('PASS','OOM','RESOURCE_LIMIT') for s in statuses) else 'FAIL'
    except BaseException:r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    finally:
        flush();zpath=report.with_suffix('.zip')
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(report,report.name)
            for f in sorted(work.rglob('*')):
                if f.is_file() and f.suffix in ('.txt','.json','.png'):z.write(f,f.relative_to(work))
        print(r['status']+'; report: '+str(zpath),flush=True)
    return 0 if r['status'] in ('PASS_GATE4D_MEASUREMENTS','PASS_GATE4D_CONVROT_BF16_DEFERRED') else 1
if __name__=='__main__':raise SystemExit(main())
