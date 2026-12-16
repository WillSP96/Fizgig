"""GPU gate 2: actual trainer subprocesses, synthetic cache, pause/resume and higher-resolution restart."""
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
    p.add_argument('--swap', type=int, default=36)
    p.add_argument('--optimizer', choices=('adamw','adamw8bit'), default='adamw')
    p.add_argument('--skip-refinement', action='store_true')
    p.add_argument('--compare-uninterrupted', action='store_true', help='Optional extra 2-epoch training run')
    a = p.parse_args()
    report_path = a.report.resolve(); report_path.parent.mkdir(parents=True,exist_ok=True)
    workspace = report_path.parent / ('gate2_run_' + time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid()))
    workspace.mkdir()
    report = {'schema':1,'status':'RUNNING','workspace':str(workspace),'checks':[], 'optimizer':a.optimizer,'swap':a.swap}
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
        cfg=fixture('dataset_512',512,5)
        out=workspace/'training';out.mkdir()
        def command(cfg,out,name,epochs,ema,extra=()):
            args=['--family','moss_image','--dit',str(model),'--dataset_config',str(cfg),'--output_dir',str(out),'--output_name',name,
                  '--network_type','oftv2','--oftv2_block_size','16','--precision','int8','--blocks_to_swap',str(a.swap),
                  '--compile_blocks','off','--gradient_checkpointing','on','--gradient_accumulation_steps','4',
                  '--optimizer_type',a.optimizer,'--learning_rate','0.00005','--ema_decay',str(ema),'--seed','42',
                  '--max_train_epochs',str(epochs),'--lr_scheduler','linear','--masked_training','--mask_floor','0.2',
                  '--save_state','--save_state_on_train_end','--keep_last_n_states','3',*extra]
            parser.parse_args(args)
            return [sys.executable,'-u',str(ROOT/'src/fizgig/families/train.py'),*args]
        def run(name,cmd):
            log=report_path.parent/f'oftv2_gate2_{name}_console.txt'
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
        def state(directory,name,epoch,steps,updates,ema):
            d=directory/f'{name}-{epoch:06d}-state'
            meta=json.loads((d/'training_state.json').read_text(encoding='utf-8'))
            assert meta['epoch']==epoch and meta['global_step']==steps
            assert meta['oftv2']['network_type']=='oftv2' and meta['oftv2_scheduler']['last_epoch']==updates
            opt=torch.load(d/'optimizer.pt',map_location='cpu',weights_only=True)
            assert len(opt['state'])==252
            for entry in opt['state'].values():
                assert int(entry['step'])==updates,(entry['step'],updates)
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
        def pause():
            (out/'.pause_requested').touch()
            log=run('pause',command(cfg,out,'gate2',2,.98))
            d,raw,m=state(out,'gate2',1,5,2,True)
            assert '[masks] masked training: 5 picture(s) with a mask' in Path(log).read_text(encoding='utf-8')
            export(out/'gate2-000001-raw.safetensors',raw,'raw');export(out/'gate2-000001.safetensors',kind='ema')
            e=torch.load(d/'ema.pt',map_location='cpu',weights_only=True)
            averaged={k:t for (k,_),t in zip(m['oftv2']['parameters'],e['shadow'])}
            export(out/'gate2-000001.safetensors', {k+'.oft_R.weight':t for k,t in averaged.items()}, 'ema')
            assert not (out/'gate2.safetensors').exists()
            return {'log':log,'state':str(d),'global_step':5,'optimizer_updates':2,'masked_samples':5}
        check('actual_trainer_pause_and_raw_ema_export',pause)
        def resume():
            (out/'.pause_requested').unlink(missing_ok=True)
            log=run('resume',command(cfg,out,'gate2',2,.98,('--resume',str(out/'gate2-000001-state'))))
            d,raw,m=state(out,'gate2',2,10,4,True)
            export(out/'gate2-raw.safetensors',raw,'raw');export(out/'gate2.safetensors',kind='ema')
            old=load_file(str(out/'gate2-000001-state'/'lora.safetensors'))
            assert any(not torch.equal(raw[k],old[k]) for k in raw)
            return {'log':log,'state':str(d),'global_step':10,'optimizer_updates':4}
        check('actual_trainer_full_resume',resume)
        if a.compare_uninterrupted:
            def compare():
                ref=workspace/'uninterrupted';ref.mkdir()
                log=run('uninterrupted',command(cfg,ref,'reference',2,.98))
                _,raw,_=state(ref,'reference',2,10,4,True)
                actual=load_file(str(out/'gate2-raw.safetensors'))
                max_abs=max((raw[k]-actual[k]).abs().max().item() for k in raw)
                for k in raw:torch.testing.assert_close(actual[k],raw[k],atol=2e-6,rtol=2e-3)
                return {'log':log,'max_abs_difference':max_abs}
            check('resume_vs_uninterrupted',compare)
        if not a.skip_refinement:
            def refinement():
                cfg2=fixture('dataset_1024',1024,1);out2=workspace/'refinement';out2.mkdir()
                log=run('refinement',command(cfg2,out2,'refine',1,0,('--oftv2_init_weights',str(out/'gate2.safetensors'))))
                d,raw,_=state(out2,'refine',1,1,1,False);export(out2/'refine.safetensors',raw,'raw')
                prev=load_file(str(out/'gate2.safetensors'));assert any(not torch.equal(raw[k],prev[k]) for k in raw)
                return {'log':log,'state':str(d),'resolution':1024,'optimizer_updates':1,'ema':False}
            check('weight_only_restart_1mp_ema_off',refinement)
        report['status']='PASS_PRODUCTION_TRAINER_GPU'
        return 0
    except BaseException:
        report['status']='FAIL';report['traceback']=traceback.format_exc();print(report['traceback'],flush=True);return 1
    finally:
        flush();print(report['status']+' — report: '+str(report_path),flush=True)


if __name__=='__main__': raise SystemExit(main())
