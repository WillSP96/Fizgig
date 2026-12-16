"""Bounded OFTv2 concept-learning qualification on generated non-private fixtures."""
from __future__ import annotations
import argparse, json, math, os, random, shutil, sys, time, traceback, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(HERE)]
os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT/'src'),str(HERE)));os.environ['PYTHONSAFEPATH']='1'
import gate_perf as perf
import gate4c as c
import gate_compile as gc
import gate_portable as gp
from dynamics_common import require
from fizgig.oftv2 import planner

PROMPTS={
 'train':'A veylora lantern on a plain blue background, flat geometric illustration',
 'heldout':'A veylora lantern on a wooden table in a sunlit room, flat geometric illustration',
 'class_control':'A lantern on a wooden table in a sunlit room, flat geometric illustration',
 'unrelated':'A red bicycle beside a flowering tree, flat geometric illustration',
}
SEEDS=[42,123]
COUNT=16
HALF=((704,704),(512,960));TWO=((1408,1408),(1024,1920))

class ResourceLimit(RuntimeError): pass
class DecoderBlocked(RuntimeError): pass

def fixture(root,shapes):
    """16 train images, 8 per bucket, same identifiable shape motif, independently varied context."""
    from PIL import Image,ImageDraw
    backgrounds=[('blue',(43,83,137)),('cream',(224,218,180)),('gray',(115,121,130)),('green',(81,120,75)),('purple',(103,67,127)),('orange',(201,130,74)),('blue',(70,118,166)),('cream',(210,193,149))]
    for bi,(folder,(w,h)) in enumerate(zip((root,root/'rectangle'),shapes)):
        images=folder/'images';images.mkdir(parents=True);(folder/'cache').mkdir()
        for i in range(8):
            rng=random.Random(19073+bi*8+i);label,bg=backgrounds[(i+bi*3)%8]
            im=Image.new('RGB',(w,h),bg);d=ImageDraw.Draw(im);mask=Image.new('L',(w,h),0);m=ImageDraw.Draw(mask)
            # A turquoise triangular body, three separate magenta circular windows and a yellow handle.
            cx=w*(.5+rng.uniform(-.075,.075));cy=h*(.52+rng.uniform(-.06,.06));s=min(w,h)*rng.uniform(.27,.34)
            def point(x,y):return (round(cx+x*s),round(cy+y*s))
            body=[point(0,-.80),point(-.89,.72),point(.89,.72)]
            d.polygon(body,fill=(27,186,179),outline=(19,49,61),width=max(2,round(s*.045)));m.polygon(body,fill=255)
            handle=[point(-.28,-1.13),point(.28,-.54)];th=max(3,round(s*.10));d.arc(handle,180,360,fill=(248,201,49),width=th);m.arc(handle,180,360,fill=255,width=th)
            for x,y in [(0,-.30),(-.37,.38),(.37,.38)]:
                box=[point(x-.14,y-.14),point(x+.14,y+.14)];d.ellipse(box,fill=(222,48,145),outline=(75,21,65),width=max(1,round(s*.025)))
            d.rectangle([point(-.72,.72),point(.72,.83)],fill=(19,49,61));m.rectangle([point(-.72,.72),point(.72,.83)],fill=255)
            stem=f'fixture{i:02}';im.save(images/(stem+'.png'));mask.save(images/(stem+'-masklabel.png'))
            (images/(stem+'.txt')).write_text(f'A veylora lantern on a plain {label} background, flat geometric illustration',encoding='utf-8')
    cfg=root/'dataset.toml';cfg.write_text(gc.mixed_config_text(root,*shapes),encoding='utf-8');return cfg


def validate_cache(cfg,shapes,stage):
    import torch
    from safetensors import safe_open
    from fizgig.dataset.image_dataset import source_stamp
    rows=[]
    for folder,(w,h) in zip((cfg.parent,cfg.parent/'rectangle'),shapes):
        for i in range(8):
            stem=f'fixture{i:02}';image=folder/'images'/(stem+'.png');caption=(folder/'images'/(stem+'.txt')).read_text(encoding='utf-8')
            filename=f'{stem}_{w:04d}x{h:04d}_mossimage.safetensors' if stage=='latents' else f'{stem}_mossimage_te.safetensors'
            path=folder/'cache'/filename
            with safe_open(str(path),framework='pt') as f:
                md=f.metadata() or {};require(md.get('architecture')=='mossimage','Wrong cache architecture')
                if stage=='latents':
                    key=f'latent_{h//16}x{w//16}';require(set(f.keys())=={key} and md.get('width')==str(w) and md.get('height')==str(h) and md.get('source')==source_stamp(image),'Incorrect latent source/shape')
                    x=f.get_tensor(key);require(tuple(x.shape)==(128,h//16,w//16) and x.dtype==torch.float32,'Invalid latent shape/dtype')
                else:
                    require(set(f.keys())=={'cond__hidden_states'} and md.get('caption1')==caption,'Incorrect text cache caption')
                    x=f.get_tensor('cond__hidden_states');require(x.ndim==2 and x.shape[1]==4096 and 0<x.shape[0]<=4096 and x.dtype==torch.bfloat16,'Invalid conditioning shape/dtype')
                require(bool(torch.isfinite(x).all()),'Nonfinite cached tensor');rows.append({'file':str(path),'shape':list(x.shape),'dtype':str(x.dtype)})
    return rows


def preflight(cfg,shapes):
    from fizgig.dataset.config import BlueprintGenerator,ConfigSanitizer,generate_dataset_group_by_blueprint,load_user_config
    from fizgig.dataset.image_dataset import ImageDataset
    ImageDataset.loss_masks=True
    bp=BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(str(cfg)),argparse.Namespace(),architecture='mossimage');group=generate_dataset_group_by_blueprint(bp.dataset_group,training=True)
    require(group.num_train_items==COUNT and len(group)==COUNT and all(getattr(it,'mask_path',None) for ds in group.datasets for items in ds.batch_manager.buckets.values() for it in items),'Actual cache/mask preflight failed')
    require({tuple(k[-2:]) for ds in group.datasets for k in ds.batch_manager.bucket_resos}==set(shapes),'Unexpected training bucket sizes')


def configure(cmd,lr,cadence,seed):
    for flag,value in (('--learning_rate',lr),('--save_every_n_epochs',cadence),('--keep_last_n_states',4),('--seed',seed)):
        require(cmd.count(flag)==1,'Expected unique production flag '+flag);cmd[cmd.index(flag)+1]=str(value)
    from fizgig.families.train import setup_parser
    a=setup_parser().parse_args(cmd[2:]);require(a.learning_rate==lr and a.save_every_n_epochs==cadence and a.keep_last_n_states==4 and a.seed==seed,'Training override validation failed')
    return cmd


def layer_stats(path,block):
    """Per projection, every independent block, bounded layer-by-layer CPU diagnostics."""
    import torch
    from safetensors import safe_open
    from fizgig.oftv2.rotation import OFTv2Rotation
    result={}
    with torch.no_grad(),safe_open(str(path),framework='pt') as f:
        for k in f.keys():
            x=f.get_tensor(k);m=OFTv2Rotation(x.shape[0]*block,block);m.weight.copy_(x);q=m.skew();r=m.rotation();eye=torch.eye(block)
            # exact Cayley error at every block, not only sampled extrema
            exact=torch.linalg.solve(eye-q,eye+q)
            row={}
            for label,t in [('generator',q),('displacement',r-eye),('orthogonality',r.mT@r-eye),('cayley_error',r-exact)]:
                n=t.norm(dim=(-2,-1));require(bool(torch.isfinite(n).all()),'Nonfinite per-layer diagnostic '+k);row[label]={'median':float(n.median()),'p95':float(torch.quantile(n,.95)),'max':float(n.max())}
            require(row['orthogonality']['max']<=.001 and row['cayley_error']['max']<=.001,'Rotation correctness limit exceeded '+k);result[k]=row
    require(len(result)==252,'Expected all 252 projections');return result


def contact_sheet(folder,variants,prompts,seeds):
    from PIL import Image,ImageDraw
    # One readable sheet per prompt, columns = configurations, rows = fixed seeds.
    for prompt in prompts:
        w=256;h=256;top=38;rowgap=22
        sheet=Image.new('RGB',(w*len(variants),top+(h+rowgap)*len(seeds)),(248,248,248));d=ImageDraw.Draw(sheet)
        for i,v in enumerate(variants):
            d.text((i*w+6,8),v,fill='black')
            for si,seed in enumerate(seeds):
                im=Image.open(folder/f'{v}__{prompt}__{seed}.png').convert('RGB');im.thumbnail((w,h));y=top+si*(h+rowgap);sheet.paste(im,(i*w,y));d.text((i*w+6,y+h+3),f'seed {seed}',fill='black')
        sheet.save(folder/f'sheet_{prompt}.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prior-report','inference-report','comfy-python','report'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--epochs',type=int,default=12,choices=[4,8,12,16,20]);p.add_argument('--timeout',type=int,default=5400);p.add_argument('--with-muon',action='store_true');p.add_argument('--with-repeat',action='store_true');p.add_argument('--with-2mp',action='store_true');a=p.parse_args()
    rp=a.report.resolve();rp.parent.mkdir(parents=True,exist_ok=True);work=rp.parent/('gate4e_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()));work.mkdir()
    r={'schema':1,'status':'RUNNING','workspace':str(work),'trials':[],'skips':[],'cache_stages':[],'decoder_regression':[],'inference':{},'manual_swarmui':'PENDING','quality_review':'PENDING','prompts':PROMPTS,'seeds':SEEDS,'epochs':a.epochs}
    def flush():perf.write_json(rp,r)
    def skip(name,why):r['skips'].append({'name':name,'reason':why});flush();print('SKIP '+name+': '+why,flush=True)
    def ready(ram=4,gpu=0):
        for i in range(31):
            rr=perf.ram_sample();gg=perf.gpu_sample()
            if rr and rr['available_gib']>=ram and (gpu==0 or gg and gg['free_gib']>=gpu):return True
            if i<30:time.sleep(2)
        return False
    def run(cmd,log,ram=4,gpu=0):
        if shutil.disk_usage(work).free/perf.GIB<2:raise ResourceLimit('Under 2 GiB disk')
        if not ready(ram,gpu):raise ResourceLimit(f'Resource recovery failed: require {ram} GiB RAM, {gpu} GiB free VRAM')
        print('Starting '+str(log),flush=True)
        try:return perf.run_child(cmd,log,a.timeout)
        except TimeoutError as e:return {'status':'RESOURCE_LIMIT','reason':str(e),'log':str(log)}
    def check(res):
        if res['status'] in ('RESOURCE_LIMIT','OOM'):raise ResourceLimit(str(res.get('reason',res['status'])))
        require(res['status']=='PASS','Child failed: '+res.get('log','unknown log'))
    flush()
    try:
        require(300<=a.timeout<=14400,'Timeout outside bounded range')
        if shutil.disk_usage(work).free/perf.GIB<16:raise ResourceLimit('Need 16 GiB free disk at startup')
        os.environ.pop('FIZGIG_OFTV2_PROFILE',None);require(not os.environ.get('FIZGIG_SIM_VRAM_GB'),'Disable simulated VRAM')
        prior=json.loads(a.prior_report.read_text(encoding='utf-8-sig'));inf=json.loads(a.inference_report.read_text(encoding='utf-8-sig'))
        require(prior['status']=='PASS_GATE4C_MEASUREMENTS' and inf['status'] in ('PASS_GATE4D_MEASUREMENTS','PASS_GATE4D_CONVROT_BF16_DEFERRED'),'Prior qualification not passed')
        paths={k:Path(prior['models'][k]['path']).resolve(strict=True) for k in ('base','vae','text_encoder')}
        for k,v in paths.items():require(c.model_identity(v)==prior['models'][k],f'Changed prior model identity: {k}');require(v==Path(inf['models'][k]).resolve(strict=True),'4C/4D model paths differ')
        convrot=Path(inf['models']['convrot']).resolve(strict=True);cr=Path(inf['comfy_root']).resolve(strict=True);ext=Path(inf['extension']).resolve(strict=True);cp=a.comfy_python.resolve(strict=True)
        old_latents=Path(inf['workspace'])/'convrot'/'latents.pt';require(old_latents.is_file(),'Missing original Gate4D-R1 local latents.pt (not included in uploaded report ZIP); restore workspace before rerunning')
        require((cr/'comfy/lora.py').is_file() and (ext/'__init__.py').is_file(),'Missing ComfyUI or OFTv2 extension')
        r['models']={k:c.model_identity(v) for k,v in {**paths,'convrot':convrot}.items()};r['comfy_root']=str(cr);r['extension']=str(ext);flush()
        h=gp.probe();hw=h['fingerprint'];r['hardware']=h;require(hw['native_bf16'] and h['int8_ok'],'Required tested INT8/native BF16 path unavailable');perf.gpu_sample=lambda:gp.selected_gpu(hw);card=hw['total_bytes']/perf.GIB;flush()
        def fit(shapes,b):
            g=perf.gpu_sample();free=min(h['free_gib'],g['free_gib']) if g else h['free_gib'];fits=planner.candidates('int8',-1,max(w*hh/1e6 for w,hh in shapes),b,free,card,native_bf16=True,int8_ok=True);return fits[0][1] if fits else None
        def phase(kind,out,adapters=None):
            out.mkdir(parents=True,exist_ok=True);job={'out':str(out),'comfy_root':str(cr),'extension':str(ext),'text_encoder':str(paths['text_encoder']),'vae':str(paths['vae']),'convrot':str(convrot),'prior_latents':str(old_latents),'prompts':PROMPTS,'seeds':SEEDS,'size':512,'steps':24,'adapters':adapters or {}};j=out/'job.json';j.write_text(json.dumps(job,indent=2),encoding='utf-8')
            res=run([str(cp),'-P','-u',str(HERE/'gate4e_child.py'),'--job',str(j),'--phase',kind],out/(kind+'_console.txt'),ram=8,gpu=5)
            js=out/(kind+'.json');return {'run':res,'result':json.loads(js.read_text(encoding='utf-8')) if js.is_file() else None}
        # Independent decoder invocations, repeated same input plus interleaved different input.
        for i in range(2):
            o=phase('regression',work/f'decoder_{i}');r['decoder_regression'].append(o);flush();check(o['run']);require(o['result']['status']=='PASS','Missing decoder result')
        import torch
        from PIL import Image
        import numpy as np
        torch.set_num_threads(min(4,os.cpu_count() or 1))
        pa=np.array(Image.open(work/'decoder_0'/'first.png'),dtype=np.int16);pb=np.array(Image.open(work/'decoder_1'/'first.png'),dtype=np.int16);d=np.abs(pa-pb);r['decoder_cross_process']={'pixel_mae':float(d.mean()),'pixel_max':int(d.max())}
        flush()
        if not all(o['result']['stable'] for o in r['decoder_regression']) or d.mean()>.25 or d.max()>3:raise DecoderBlocked('Repeated isolated cloned-input VAE decoding remains unstable; stop before lengthy training')
        def cache(name,shapes):
            cfg=fixture(work/('data_'+name),shapes)
            for stage,weight in [('latents',paths['vae']),('text',paths['text_encoder'])]:
                res=run([sys.executable,'-P','-u',str(ROOT/'src/fizgig/families/cache.py'),'--family','moss_image','--stage',stage,'--dataset_config',str(cfg),'--model',str(weight)],work/f'cache_{name}_{stage}.txt',ram=8)
                res.update(name=name,stage=stage);r['cache_stages'].append(res);flush();check(res);res['validated']=validate_cache(cfg,shapes,stage);flush()
            preflight(cfg,shapes);return cfg
        shape=HALF;s16=fit(shape,16);s32=fit(shape,32)
        if s16 is None or s32 is None:raise ResourceLimit('No conservative common half-MP fit for b16 and b32')
        swap=max(s16,s32);cfg=cache('main',shape)
        def trial(name,block,lr,optimizer,config,shapes,epochs,swap,ema=True,init=None):
            out=work/name;out.mkdir();t={'name':name,'status':'RUNNING','block':block,'lr':lr,'optimizer':optimizer,'epochs':epochs,'swap':swap,'shape':shapes,'ema':ema,'init':str(init) if init else None,'runs':[],'checkpoints':[]};r['trials'].append(t);flush()
            try:
                # Save every four epochs; retain all bounded diagnostic states (up to final + four).
                cmd=configure(c.build_command(paths['base'],paths['vae'],paths['text_encoder'],config,out,shapes[0],'int8',swap,optimizer=optimizer,ema=ema,init=init,epochs=epochs,block=block),lr,min(4,epochs),perf.SEED)
                # Use the same pause/resume boundary for every matched trial to avoid a resume-vs-fresh confound.
                resume_test=init is None and epochs>4
                if resume_test:(out/'.pause_requested').touch()
                for part in (['initial','resume'] if resume_test else ['initial']):
                    obs=out/part
                    if part=='resume':
                        (out/'.pause_requested').unlink(missing_ok=True);cmd=configure(c.build_command(paths['base'],paths['vae'],paths['text_encoder'],config,out,shapes[0],'int8',swap,optimizer=optimizer,ema=ema,resume=out/'probe-000001-state',epochs=epochs,block=block),lr,min(4,epochs),perf.SEED)
                    res=run([sys.executable,'-P','-u',str(HERE/'gate4c_probe.py'),'--obs',str(obs),'--',*cmd[2:]],out/(part+'_console.txt'),ram=4);t['runs'].append(res);flush();check(res)
                    log=Path(res['log']).read_text(encoding='utf-8',errors='replace');require('PASS_GATE4C_PRODUCTION_CHILD' in log and '[OFTv2] production streaming load completed' in log,'Actual trainer/streaming loader unverified')
                    tr=json.loads((obs/'trace.json').read_text(encoding='utf-8'));ob=json.loads((obs/'production.json').read_text(encoding='utf-8'));m=perf.memory_metrics(res);expected_epochs=1 if resume_test and part=='initial' else epochs-1 if resume_test else epochs
                    require(tr['base_after']['match'] and tr['updates']==expected_epochs*(COUNT//4) and ob['mask_calls']==expected_epochs*COUNT,'Frozen base, update or mask count mismatch');require(len(m['epochs'])==len(m['epoch_memory'])==expected_epochs and all(e.get('int8_fallback_calls',-1)==0 for e in m['epoch_memory']),'Missing epoch data or INT8 fallback')
                    if part=='resume':require(ob['restored_raw'] and ob['restored_optimizer'],'Resume restoration failed')
                    if init:require(ob.get('initialized_weights'),'Fresh continuation initialization not observed')
                    t.setdefault('base_hashes',[]).append(tr['base']['sha256']);require(len(set(t['base_hashes']))==1,'Frozen base changed across resume');t.setdefault('metrics',[]).append(m);flush()
                    if resume_test and part=='initial':
                        state=out/'probe-000001-state';require(state.is_dir(),'Pause state missing');meta=json.loads((state/'training_state.json').read_text(encoding='utf-8'));require(meta['epoch']==1 and meta['global_step']==COUNT,'Pause counters mismatch')
                for epoch in sorted(set(range(4,epochs,4))|{epochs}):
                    v=c.verify(out,epoch,COUNT,optimizer,'int8',swap,'auto',False,ema,block);v['epoch']=epoch;v['layer_rotation']=layer_stats(Path(v['export']),block);t['checkpoints'].append(v);flush()
                t['final']={k:v for k,v in t['checkpoints'][-1].items() if k!='layer_rotation'}
                for v in t['checkpoints']:
                    meta=json.loads((Path(v['state'])/'training_state.json').read_text(encoding='utf-8'));require(float(meta['learning_rate'])==lr,'Checkpoint LR differs from requested rate')
                # Record loss traces, not a semantic-quality pass criterion. Resume may append or start a fresh log.
                loss=out/'.fizgig_loss_probe.jsonl';require(loss.is_file(),'Missing training loss trace');rows=[json.loads(x) for x in loss.read_text(encoding='utf-8').splitlines() if x.strip()];require([x['s'] for x in rows]==list(range(1,COUNT*epochs+1)) and all(math.isfinite(x['l']) and math.isfinite(x['lr']) for x in rows),'Incomplete or nonfinite training loss trace');t['loss_trace']=rows
                t['status']='PASS';return t
            except ResourceLimit:t['status']='RESOURCE_LIMIT';t['traceback']=traceback.format_exc();raise
            except Exception:t['status']='FAIL';t['traceback']=traceback.format_exc();raise
            finally:flush();print(name+': '+t['status'],flush=True)
        runs=[]
        for name,b,lr,opt in [('adamw_b16_lr5e5',16,5e-5,'adamw'),('adamw_b16_lr1e4',16,1e-4,'adamw'),('adamw_b32_lr1e4',32,1e-4,'adamw')]+([('adamw_b16_repeat',16,5e-5,'adamw')] if a.with_repeat else [])+([('muon_b16_lr1e4',16,1e-4,'muon')] if a.with_muon else []):
            runs.append(trial(name,b,lr,opt,cfg,shape,a.epochs,swap))
            require(len({t['base_hashes'][0] for t in runs})==1,'Frozen base differs across matched trials')
        if not a.with_repeat:skip('adamw_repeat','Optional additional same-setting repeat not requested')
        if not a.with_muon:skip('muon','Optional optimizer comparison not requested')
        adapters={t['name']:t['final']['ema_export'] for t in runs};adapters['baseline_early']=runs[0]['checkpoints'][0]['ema_export'] if a.epochs>4 else runs[0]['final']['ema_export']
        if a.epochs==4:adapters.pop('baseline_early')
        if a.with_2mp:
            s=fit(TWO,16)
            if s is None:skip('2mp','Conservative planner rejects 2 MP; no marginal override')
            else:
                try:
                    highcfg=cache('2mp',TWO);hi=trial('continuation_2mp',16,5e-5,'adamw',highcfg,TWO,4,s,ema=False,init=Path(runs[0]['final']['ema_export']));adapters['continuation_2mp']=hi['final']['export']
                except ResourceLimit as e:
                    skip('2mp',str(e));require(ready(8,5),'Resources did not recover after optional continuation stop')
        else:skip('2mp','Optional recaching/weight-only continuation not requested')
        out=work/'learning_inference'
        for kind in ('encode','sample','decode'):
            entry=phase(kind,out,adapters);r['inference'][kind]=entry;flush();check(entry['run']);require(entry['result']['status']=='PASS','Missing inference result')
        contact_sheet(out,['base',*adapters],PROMPTS,SEEDS)
        r['manual_swarmui_adapter']=runs[0]['final']['ema_export'];r['status']='PASS_GATE4E_MEASUREMENTS_REVIEW_REQUIRED';r['quality_review']='REQUIRED: compare target motif, context, unrelated controls and fixed-seed baseline; no automatic winner';flush()
    except DecoderBlocked:r['status']='BLOCKED_DECODER_INTEGRITY';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    except ResourceLimit:r['status']='PARTIAL_RESOURCE_LIMIT';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    except BaseException:r['status']='FAIL';r['traceback']=traceback.format_exc();print(r['traceback'],flush=True)
    finally:
        flush();zpath=rp.with_suffix('.zip')
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.write(rp,rp.name)
            for f in sorted(work.rglob('*')):
                if f.is_file() and (f.suffix in ('.txt','.json','.jsonl','.png','.toml')):z.write(f,f.relative_to(work))
        print(r['status']+'; report: '+str(zpath),flush=True)
    return 0 if r['status']=='PASS_GATE4E_MEASUREMENTS_REVIEW_REQUIRED' else 1
if __name__=='__main__':raise SystemExit(main())
