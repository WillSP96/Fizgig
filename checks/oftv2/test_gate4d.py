import sys
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference_contract import expected,validate_export,validate_mapping,assess_latents

def test_all_mapping():
    e=expected();assert len(e)==252
    m={k.removesuffix('.oft_R.weight'):v[0] for k,v in e.items()}
    class Adapter:
        def __init__(self,k):self.loaded_keys={k}
    p={v[0]:Adapter(k) for k,v in e.items()};assert validate_mapping(m,p,Adapter)=={'adapter_patches':252,'physical_weights':168,'qkv_slices':126}
    k=next(iter(m));m[k]=('wrong',(0,0,3072))
    with pytest.raises(ValueError):validate_mapping(m,p,Adapter)

def test_export():
    e=expected();b=8;data={k:torch.zeros(d//b,b*(b-1)//2) for k,(_,d) in e.items()};meta={'network_type':'oftv2','rotation':'unscaled_neumann5','oftv2_format':'1','oftv2_block_size':str(b)}
    k=next(iter(data));data[k][0,0]=.001;assert validate_export(data,meta)['tensors']==252
    data[k][0,0]=float('nan')
    with pytest.raises(ValueError):validate_export(data,meta)

def test_baseline_and_effect():
    a=torch.ones(32);d={'base':a,'base_repeat':a+.0001,'zero':a.clone(),'ema_05':a+.01,'ema_1':a+.02,'ema_15':a+.03,'raw_1':a+.025}
    r=assess_latents(d);assert r['zero_equivalent'] and r['nonzero_effect_above_repeat'] and r['baseline_stable']
    d['zero']=a+.05;assert not assess_latents(d)['zero_equivalent']
    d['zero']=a;d['base_repeat']=a+.1;assert not assess_latents(d)['baseline_stable']
