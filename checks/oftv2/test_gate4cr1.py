"""Gate 4C-R1 CPU checks: retry cache validation."""
import json
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from gate4c import real_fixture, validate_fixture_cache, reuse_validated_latents, model_identity


def make_latents(root,shapes):
    from fizgig.dataset.image_dataset import source_stamp
    for folder,(w,h) in zip((root,root/'rectangle'),shapes):
        for i in range(4):
            stem=f'fixture{i:02}';path=folder/'cache'/f'{stem}_{w:04d}x{h:04d}_mossimage.safetensors'
            save_file({f'latent_{h//16}x{w//16}':torch.ones(128,h//16,w//16)},str(path),metadata={
                'architecture':'mossimage','width':str(w),'height':str(h),'source':source_stamp(folder/'images'/f'{stem}.png')})


def test_retry_cache_and_payload_validation(tmp_path):
    shapes=((64,64),(64,96));work=tmp_path/'old';old=real_fixture(work/'data_main',shapes).parent
    make_latents(old,shapes);vae=tmp_path/'vae';vae.touch()
    report=tmp_path/'previous.json';report.write_text(json.dumps({'workspace':str(work),'models':{'vae':model_identity(vae)},'cache_stages':[{'status':'PASS','log':str(work/'cache_main_latents.txt')}]}))
    new=real_fixture(tmp_path/'new',shapes).parent
    records,why=reuse_validated_latents(report,new,shapes,vae)
    assert len(records)==8 and why=='recorded VAE identity matched'
    for f in old.rglob('*.safetensors'):assert (new/f.relative_to(old)).read_bytes()==f.read_bytes()
    for folder in (new,new/'rectangle'):
        for i in range(4):
            stem=f'fixture{i:02}';save_file({'cond__hidden_states':torch.ones(3,4096,dtype=torch.bfloat16)},str(folder/'cache'/f'{stem}_mossimage_te.safetensors'),metadata={'architecture':'mossimage','caption1':(folder/'images'/f'{stem}.txt').read_text()})
    assert len(validate_fixture_cache(new,shapes,'text'))==8
    (new/'images'/'fixture00.txt').write_text('changed')
    with pytest.raises(RuntimeError,match='Wrong cached caption'):validate_fixture_cache(new,shapes,'text')
    with pytest.raises(RuntimeError,match='Prior fixture content differs'):reuse_validated_latents(report,new,shapes,vae)
    vae.write_bytes(b'different')
    with pytest.raises(RuntimeError,match='VAE identity differs'):reuse_validated_latents(report,new,shapes,vae)


def test_corrupt_latents_rejected(tmp_path):
    shapes=((64,64),(64,96));old=real_fixture(tmp_path/'old'/'data_main',shapes).parent;make_latents(old,shapes)
    p=next(old.glob('cache/*.safetensors'));p.write_bytes(b'corrupt')
    with pytest.raises(Exception):validate_fixture_cache(old,shapes,'latents')


def test_resource_stop_classification(tmp_path,monkeypatch):
    import gate4c as g
    from types import SimpleNamespace
    paths=[tmp_path/n for n in ('base','vae','te')]
    for p in paths:p.touch()
    report=tmp_path/'report.json'
    monkeypatch.setattr(sys,'argv',['gate4c.py','--model',str(paths[0]),'--vae',str(paths[1]),'--text-encoder',str(paths[2]),'--report',str(report)])
    monkeypatch.setattr(g.shutil,'disk_usage',lambda p:SimpleNamespace(free=30*g.perf.GIB))
    monkeypatch.setattr(g.gp,'probe',lambda:{'fingerprint':{'native_bf16':True,'total_bytes':8*g.perf.GIB},'int8_ok':True,'free_gib':7.03})
    monkeypatch.setattr(g.gp,'selected_gpu',lambda hw: {'free_gib':7.03})
    monkeypatch.setattr(g.perf,'gpu_sample',lambda:None)
    monkeypatch.setattr(g.perf,'ram_sample',lambda *a:{'available_gib':20})
    monkeypatch.setattr(g,'validate_fixture_cache',lambda *a:[])
    def child(cmd,log,timeout):
        log.write_text('cache log');return {'status':'RESOURCE_LIMIT' if 'text' in cmd else 'PASS','reason':'RAM guard','seconds':1,'log':str(log)}
    monkeypatch.setattr(g.perf,'run_child',child)
    assert g.main()==1
    r=json.loads(report.read_text());assert r['status']=='PARTIAL_RESOURCE_LIMIT' and not r['trials']
    assert r['cache_stages'][-1]['status']=='RESOURCE_LIMIT' and report.with_suffix('.zip').is_file()
