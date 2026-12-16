"""Recover Gate 4E images without training, encoding prompts or sampling again."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, time, traceback, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
PRIMARY=('adamw_b16_lr5e5','adamw_b16_lr1e4','adamw_b32_lr1e4')
class ResourceLimit(RuntimeError):pass
class DecoderBlocked(RuntimeError):pass

def require(c,msg):
    if not c:raise RuntimeError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,r):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def keys(j):
    require(j['size']==512 and j['seeds']==[42,123] and set(j['prompts'])=={'train','heldout','class_control','unrelated'},'Unexpected original sampling settings')
    require(set(PRIMARY)<=set(j['adapters']),'Primary adapters missing')
    variants=['base',*j['adapters']];names=[f'{v}__{p}__{s}' for v in variants for p in j['prompts'] for s in j['seeds']]+['base_repeat__train__42']
    require(all(n.isascii() and n.replace('_','').isalnum() for n in names) and len(set(names))==len(names),'Invalid latent keys')
    return variants,names

def validate_prior(r,j):
    require(r['schema']==1 and r['status']=='PARTIAL_RESOURCE_LIMIT','Expected original partial Gate 4E report')
    require(r['inference']['sample']['run']['status']=='PASS' and r['inference']['sample']['result']['status']=='PASS','Sampling not passed')
    require(r['inference']['decode']['run']['status'] in ('OOM','RESOURCE_LIMIT'),'Not a decode resource failure')
    require(all(t['status']=='PASS' for t in r['trials']) and set(PRIMARY)<={t['name'] for t in r['trials']},'Training incomplete')
    require(len(r['decoder_regression'])==2 and all(t['result']['stable'] for t in r['decoder_regression']),'Prior decoder integrity not passed')
    require(r['decoder_cross_process']['pixel_mae']<=.25 and r['decoder_cross_process']['pixel_max']<=3,'Prior cross-process regression failed')
    require(j['prompts']==r['prompts'] and j['seeds']==r['seeds'] and j['comfy_root']==r['comfy_root'] and j['vae']==r['models']['vae']['path'],'Original job/report mismatch')
    variants,names=keys(j);cases=r['inference']['sample']['result']['cases'];require(all(n in cases for n in names),'Missing sampling record')
    return variants,names

def compare(p,q):
    import numpy as np
    from PIL import Image
    with Image.open(p) as a,Image.open(q) as b:
        require(a.size==b.size==(512,512) and a.mode==b.mode=='RGB','Unexpected output image format');d=np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16))
    return {'pixel_mae':float(d.mean()),'pixel_max':int(d.max())}
def stable(d):return d['pixel_mae']<=.25 and d['pixel_max']<=3

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior-report',required=True,type=Path);p.add_argument('--comfy-python',required=True,type=Path);p.add_argument('--report',required=True,type=Path);p.add_argument('--backend',choices=['auto','gpu','cpu'],default='auto');p.add_argument('--timeout',type=int,default=900);a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4er1_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r={'schema':1,'status':'RUNNING','workspace':str(work),'prior_report':str(a.prior_report.resolve()),'attempts':[],'quality_review':'PENDING','manual_swarmui':'PENDING'}
    def flush():write(rp,r)
    try:
        import torch
        import gate_perf as perf
        from gate4e import contact_sheet
        require(60<=a.timeout<=3600,'Invalid per-image timeout');require(a.comfy_python.is_file(),'Missing ComfyUI Python');require(shutil.disk_usage(work).free>=2*2**30,'Need 2 GiB free disk')
        prior=read(a.prior_report);source=Path(prior['workspace'])/'learning_inference';j=read(source/'job.json');variants,names=validate_prior(prior,j)
        require(Path(j['out']).resolve()==source.resolve(),'Original job workspace mismatch')
        vae=Path(j['vae']);md=prior['models']['vae'];require(vae.stat().st_size==md['size'] and vae.stat().st_mtime_ns==md['mtime_ns'],'VAE changed since sampling')
        latfile=source/'latents.pt';r['latent_sha256']=sha(latfile);r['prior_report_sha256']=sha(a.prior_report);r['vae_sha256']=sha(vae)
        lat=torch.load(latfile,weights_only=True,map_location='cpu');require(isinstance(lat,dict) and set(lat)==set(names),'Missing or extra saved latents')
        require(all(isinstance(x,torch.Tensor) and tuple(x.shape)==(1,128,32,32) and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) for x in lat.values()),'Invalid saved latent tensor')
        equal=torch.equal(lat['base__train__42'],lat['base_repeat__train__42']);r['baseline_latents_equal']=equal;del lat
        r['prior_status']=prior['status'];r['training_trials']=[{'name':t['name'],'status':t['status'],'final':t['final']} for t in prior['trials']];r['skips']=prior['skips'];r['prompts']=j['prompts'];r['seeds']=j['seeds'];r['manual_swarmui_adapter']=j['adapters'][PRIMARY[0]]
        j['latents']=str(latfile.resolve());job=work/'job.json';write(job,j);flush()
        def attempt(backend):
            folder=work/backend;folder.mkdir();entry={'backend':backend,'status':'RUNNING','runs':[]};r['attempts'].append(entry);flush()
            try:
                for i,(name,key) in enumerate([(n,n) for n in names]+[('identical_input_repeat','base__train__42')],1):
                    # Fresh process for each decode; no retained CUDA allocator or VAE state.
                    for wait in range(31):
                        ram=perf.ram_sample();gpu=perf.gpu_sample() if backend=='gpu' else None
                        if ram and ram['available_gib']>=8 and (backend=='cpu' or gpu and gpu['free_gib']>=5):break
                        if wait==30:raise ResourceLimit('Memory did not recover before '+name)
                        time.sleep(2)
                    print(f'{backend} {i}/{len(names)+1}: {name}',flush=True)
                    try:res=perf.run_child([str(a.comfy_python),'-P','-u',str(HERE/'gate4er1_child.py'),'--job',str(job),'--key',key,'--out',str(folder/name),'--backend',backend],folder/(name+'_console.txt'),a.timeout)
                    except TimeoutError as e:res={'status':'RESOURCE_LIMIT','reason':str(e)}
                    entry['runs'].append({'name':name,**res});flush()
                    if res['status'] in ('OOM','RESOURCE_LIMIT'):raise ResourceLimit(str(res.get('reason',res['status'])))
                    require(res['status']=='PASS','Decoder child failed: '+name)
                    result=read(folder/(name+'.json'));require(result['status']=='PASS' and result['backend']==backend and result['key']==key and not result['input_mutated'],'Invalid child result');entry['runs'][-1]['decode']=result;flush()
                entry['identical_input_repeat']=compare(folder/'base__train__42.png',folder/'identical_input_repeat.png');entry['baseline_repeat']=compare(folder/'base__train__42.png',folder/'base_repeat__train__42.png')
                if not stable(entry['identical_input_repeat']) or (equal and not stable(entry['baseline_repeat'])):raise DecoderBlocked('Repeated baseline decoding exceeds tolerance')
                require(len({x['decode']['vae_dtype'] for x in entry['runs']})==1,'Inconsistent VAE dtype')
                entry['status']='PASS';return folder
            except ResourceLimit:entry['status']='RESOURCE_LIMIT';raise
            except DecoderBlocked:entry['status']='BLOCKED_DECODER_INTEGRITY';raise
            except Exception:entry['status']='FAIL';raise
            finally:flush()
        try:folder=attempt('cpu' if a.backend=='cpu' else 'gpu')
        except ResourceLimit:
            if a.backend!='auto':raise
            print('GPU resource limit; restarting entire decode set on CPU',flush=True);folder=attempt('cpu')
        require(sha(latfile)==r['latent_sha256'] and sha(vae)==r['vae_sha256'] and sha(a.prior_report)==r['prior_report_sha256'],'Original inputs changed during recovery')
        contact_sheet(folder,variants,j['prompts'],j['seeds']);r['selected_backend']=folder.name;r['comparison_directory']=str(folder);r['quality_review']='REQUIRED: compare learned motif, held-out contexts and unrelated controls';r['status']='PASS_GATE4E_MEASUREMENTS_REVIEW_REQUIRED'
    except ResourceLimit:r['status']='PARTIAL_RESOURCE_LIMIT';r['traceback']=traceback.format_exc()
    except DecoderBlocked:r['status']='BLOCKED_DECODER_INTEGRITY';r['traceback']=traceback.format_exc()
    except Exception:r['status']='FAIL';r['traceback']=traceback.format_exc()
    finally:
        flush();zpath=rp.with_suffix('.zip')
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(rp,rp.name)
            for f in sorted(work.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.txt','.png') and (f.suffix!='.png' or f.parent.name==r.get('selected_backend')):z.write(f,f.relative_to(work))
        print(r['status']+'; report: '+str(zpath),flush=True)
    return 0 if r['status']=='PASS_GATE4E_MEASUREMENTS_REVIEW_REQUIRED' else 1
if __name__=='__main__':raise SystemExit(main())
