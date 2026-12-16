"""GPU gate 3: GUI-generated commands, Auto memory plan, sustained smoke tests, AdamW8bit and 2 MP."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--two-mp-swap', type=int, default=40, choices=range(41))
    a = p.parse_args()
    report_path = a.report.resolve(); report_path.parent.mkdir(parents=True,exist_ok=True)
    workspace = report_path.parent / ('gate3_run_' + time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid()))
    workspace.mkdir()
    report = {'schema':1,'status':'RUNNING','workspace':str(workspace),'checks':[], 'two_mp_swap':a.two_mp_swap}
    def flush():
        tmp = report_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(report_path)
    def check(name, fn):
        entry={'name':name,'status':'RUNNING'};report['checks'].append(entry);flush();start=time.perf_counter()
        print('\n--- '+name+' ---',flush=True)
        try:
            entry['metrics']=fn();entry['status']='PASS'
        except BaseException:
            entry['status']='FAIL';entry['traceback']=traceback.format_exc();print(entry['traceback'],flush=True);raise
        finally:
            entry['seconds']=round(time.perf_counter()-start,3);flush();print(name+': '+entry['status'],flush=True)
    flush()
    try:
        import torch
        from PIL import Image, ImageDraw
        from safetensors import safe_open
        from safetensors.torch import load_file
        from fizgig.dataset.config import BlueprintGenerator,ConfigSanitizer,generate_dataset_group_by_blueprint,load_user_config
        from fizgig.families.cache import save_latents,save_cond,save_cond_file
        from fizgig.families.moss_image import MOSS_IMAGE
        from fizgig.families.train import setup_parser
        from fizgig.families import form, launch
        from fizgig.oftv2.gui import LABEL
        from fizgig.oftv2.trainer import optimizer_moments
        assert torch.cuda.is_available(), 'CUDA not available'
        assert a.model.is_file(), 'MOSS checkpoint not found'
        report.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),model=str(a.model.resolve()))
        model=a.model.resolve();flush()
        # Validate every training CLI flag against the real parser before loading model weights.
        parser=setup_parser()
        def fixture(name,side,count):
            root=workspace/name; images=root/'images'; cache=root/'cache';images.mkdir(parents=True);cache.mkdir()
            for i in range(count):
                im=Image.new('RGB',(side,side),(30+i*20,60,90));draw=ImageDraw.Draw(im)
                draw.rectangle((side//4,side//4,side*3//4,side*3//4), fill=(180,100,50))
                im.save(images/f'fixture{i:02}.png')
                (images/f'fixture{i:02}.txt').write_text('synthetic geometric fixture',encoding='utf-8')
                mask=Image.new('L',(side,side),0);ImageDraw.Draw(mask).rectangle((side//4,side//4,side*3//4,side*3//4),fill=255)
                mask.save(images/f'fixture{i:02}-masklabel.png')
            config=root/'dataset.toml'
            config.write_text(f'[general]\nresolution = [{side}, {side}]\ncaption_extension = ".txt"\nbatch_size = 1\nnum_repeats = 1\nenable_bucket = false\n[[datasets]]\nimage_directory = {json.dumps(images.as_posix())}\ncache_directory = {json.dumps(cache.as_posix())}\n',encoding='utf-8')
            bp=BlueprintGenerator(ConfigSanitizer()).generate(load_user_config(str(config)),argparse.Namespace(),architecture=MOSS_IMAGE.arch_id)
            ds=generate_dataset_group_by_blueprint(bp.dataset_group).datasets[0]
            n=0
            for _,batch in ds.retrieve_latent_cache_batches(1):
                for item in batch:
                    g=torch.Generator().manual_seed(24680+int(Path(item.item_key).stem[-2:]))
                    save_latents(MOSS_IMAGE,item,torch.randn(128,side//16,side//16,generator=g))
                    save_cond(MOSS_IMAGE,item,{'hidden_states':torch.randn(8,4096,generator=g).bfloat16()})
                    n+=1
            assert n==count,(n,count)
            save_cond_file(MOSS_IMAGE, str(cache/'uncond_mossimage_te.safetensors'), '', {'hidden_states':torch.zeros(8,4096,dtype=torch.bfloat16)})
            return config
        def command(cfg,out,name,epochs,ema, *, precision='auto', swap='Auto (detect from GPU)', optimizer='adamw', init='', resume='', side=1024):
            # Use the same GUI form -> CLI builder as web/server.py. Real latent/text caching is not part of this gate.
            v={**form.DEFAULTS,'FAMILY_KIND':'standard','NETWORK_TYPE':LABEL,'OFTV2_BLOCK_SIZE':'16',
               'OFTV2_INIT_WEIGHTS':init,'RESUME_TRAINING':resume,'LORA_NAME':name,'LORA_OUTPUT_DIR':str(out),
               'MAX_TRAIN_EPOCHS':str(epochs),'LEARNING_RATE':'5e-5','LR_SCHEDULER':'constant',
               'OPTIMIZER_TYPE':optimizer,'OPTIMIZER_ARGS':'','GRADIENT_ACCUMULATION':'4','MAX_GRAD_NORM':'1.0',
               'FAMILY_PRECISION':launch.PRECISION_LABELS[precision],'BLOCKS_SWAP':str(swap),
               'FAMILY_EMA':'0.98 (recommended)' if ema else 'Off','MASKED_TRAINING':True,'MASK_FLOOR':'0.2',
               'DATASET_MEGAPIXELS':str(side*side/1e6),'SAVE_STATE':True,'SAVE_STATE_ON_TRAIN_END':True,
               'SAVE_EVERY_N_EPOCHS':'1','KEEP_LAST_N_STATES':'3','SAMPLE_ENABLED':False,'ENABLE_CACHE':False}
            st=form.inputs(MOSS_IMAGE,v,models={'moss_image_dit':str(model)},python=sys.executable,repo_dir=str(ROOT),
                           image_folder=str(cfg.parent/'images'),cache_root=str(cfg.parent/'cache'),samples_dir=str(out/'sample'))
            st['DATASET_CONFIG']=str(cfg)
            cmd=launch.train_command(MOSS_IMAGE,st,launch.LaunchPlan())
            args=cmd[2:]; parser.parse_args(args)
            assert args[args.index('--dit')+1]==str(model) and '--masked_training' in args
            assert '--adaptive_lr' not in args and '--sample_prompts' not in args
            return [cmd[0],'-u',*cmd[1:]]
        def run(name,cmd):
            log=report_path.parent/f'oftv2_gate3_{name}_console.txt'
            with log.open('w',encoding='utf-8',errors='replace') as f:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',
                                      env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                try:
                    for line in proc.stdout:
                        f.write(line);f.flush();print(line,end='',flush=True)
                    code=proc.wait()
                finally:
                    if proc.poll() is None: proc.terminate();proc.wait()
            if code: raise RuntimeError(f'Trainer exit {code}; see {log}')
            return str(log)
        def state(directory,name,epoch,steps,updates,ema,optimizer='adamw'):
            d=directory/f'{name}-{epoch:06d}-state'
            meta=json.loads((d/'training_state.json').read_text(encoding='utf-8'))
            assert meta['epoch']==epoch and meta['global_step']==steps
            assert meta['oftv2']['network_type']=='oftv2' and meta['oftv2_scheduler']['last_epoch']==updates
            opt=torch.load(d/'optimizer.pt',map_location='cpu',weights_only=True)
            assert len(opt['state'])==252
            for entry in opt['state'].values():
                assert int(entry['step'])==updates,(entry['step'],updates)
            if optimizer=='adamw8bit':
                assert meta['optimizer']=='AdamW8bit', meta['optimizer']
                assert all(all(optimizer_moments(e).get(k, torch.empty(0)).dtype == torch.uint8 for k in ('state1', 'state2')) for e in opt['state'].values()), 'Missing quantized optimizer moments for one or more full-size OFTv2 parameters'
            else:
                assert meta['optimizer']=='AdamW', meta['optimizer']
            raw=load_file(str(d/'lora.safetensors'))
            assert len(raw)==252 and sum(t.numel() for t in raw.values())==7418880
            assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in raw.values())
            assert any(torch.count_nonzero(t) for t in raw.values())
            assert (d/'ema.pt').is_file()==ema
            if ema:
                e=torch.load(d/'ema.pt',map_location='cpu',weights_only=True)
                assert e['n']==updates and len(e['shadow'])==252
            return d,raw,meta
        def export(path,raw=None,kind=None):
            with safe_open(str(path),framework='pt') as f:
                md=f.metadata();assert md['network_type']=='oftv2' and md['oftv2_block_size']=='16'
                if kind: assert md['oftv2_weights']==kind
                assert len(f.keys())==252
                for k in f.keys():
                    t=f.get_tensor(k);assert t.dtype==torch.float32 and torch.isfinite(t).all()
                    if raw is not None:torch.testing.assert_close(t,raw[k],rtol=0,atol=0)
        def summarize(log, meta, **extra):
            import re
            text=Path(log).read_text(encoding='utf-8')
            peaks=[float(n) for n in re.findall(r'peak VRAM ([0-9.]+) GB',text)]
            times=[float(n) for n in re.findall(r'([0-9.]+)s/step',text)]
            assert peaks and times, 'Missing trainer epoch metrics'
            settings=meta['oftv2']['settings']
            return {'log':log,'precision':settings['precision'],'swap':settings['swap'],
                    'peak_reserved_gib':max(peaks),'seconds_per_microbatch_by_epoch':times,**extra}
        cfg=fixture('dataset_1024',1024,8); out=workspace/'main_1mp';out.mkdir()
        def main1():
            (out/'.pause_requested').touch()
            log=run('main_1mp_pause',command(cfg,out,'main',2,True))
            d,raw,m=state(out,'main',1,8,2,True)
            export(out/'main-000001-raw.safetensors',raw,'raw');export(out/'main-000001.safetensors',kind='ema')
            assert m['oftv2']['settings']['precision']=='int8'
            assert '[OFTv2] memory plan: int8' in Path(log).read_text(encoding='utf-8')
            return summarize(log,m,global_step=8,optimizer_updates=2,ema=True,state=str(d))
        check('gui_command_auto_1mp_pause',main1)
        def main2():
            (out/'.pause_requested').unlink(missing_ok=True)
            log=run('main_1mp_resume',command(cfg,out,'main',2,True,resume=str(out/'main-000001-state')))
            d,raw,m=state(out,'main',2,16,4,True)
            export(out/'main-raw.safetensors',raw,'raw');export(out/'main.safetensors',kind='ema')
            old=load_file(str(out/'main-000001-state'/'lora.safetensors'))
            assert any(not torch.equal(raw[k],old[k]) for k in raw)
            assert 'restored resolved memory plan' in Path(log).read_text(encoding='utf-8')
            return summarize(log,m,global_step=16,optimizer_updates=4,ema=True,state=str(d))
        check('gui_command_auto_1mp_resume',main2)
        def opt8():
            import bitsandbytes
            report['bitsandbytes']=getattr(bitsandbytes,'__version__','unknown');flush()
            c=fixture('dataset_512',512,5);o=workspace/'optimizer8';o.mkdir()
            (o/'.pause_requested').touch()
            log=run('adamw8bit_pause',command(c,o,'opt8',2,False,precision='int8',swap='36',optimizer='adamw8bit',side=512))
            d,raw,m=state(o,'opt8',1,5,2,False,'adamw8bit')
            (o/'.pause_requested').unlink()
            log2=run('adamw8bit_resume',command(c,o,'opt8',2,False,precision='int8',swap='36',optimizer='adamw8bit',side=512,resume=str(d)))
            d2,raw2,m2=state(o,'opt8',2,10,4,False,'adamw8bit')
            export(o/'opt8.safetensors',raw2,'raw');assert any(not torch.equal(raw[k],raw2[k]) for k in raw)
            return {'pause':summarize(log,m,optimizer_updates=2),'resume':summarize(log2,m2,optimizer_updates=4,state=str(d2))}
        check('adamw8bit_real_quantized_moments_and_resume',opt8)
        def refinement():
            c=fixture('dataset_1408',1408,4);o=workspace/'refine_2mp';o.mkdir()
            log=run('refine_2mp',command(c,o,'refine',2,False,precision='int8',swap=str(a.two_mp_swap),side=1408,init=str(out/'main.safetensors')))
            d,raw,m=state(o,'refine',2,8,2,False);export(o/'refine.safetensors',raw,'raw')
            old=load_file(str(out/'main.safetensors'));assert any(not torch.equal(raw[k],old[k]) for k in raw)
            return summarize(log,m,global_step=8,optimizer_updates=2,ema=False,state=str(d),resolution=1408)
        check('2mp_weight_only_restart_and_training',refinement)
        report['status']='PASS_GATE3_GPU'
        return 0
    except BaseException:
        report['status']='FAIL';report['traceback']=traceback.format_exc();print(report['traceback'],flush=True);return 1
    finally:
        flush();print(report['status']+' — report: '+str(report_path),flush=True)


if __name__=='__main__': raise SystemExit(main())
