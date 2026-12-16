"""Exercise the actual installed ComfyUI and OFTv2 extension, without starting its server or loading model weights."""
from __future__ import annotations
import argparse
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comfy-root', type=Path, required=True)
    p.add_argument('--extension', type=Path, help='Default: ComfyUI/custom_nodes/ComfyUI-OFTv2')
    p.add_argument('--report', type=Path, default=Path('oftv2_comfy_report.json'))
    args = p.parse_args()
    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': 1, 'status': 'RUNNING', 'checks': [], 'python': sys.version, 'loader_messages': []}

    def flush():
        tmp = report_path.with_suffix(report_path.suffix + '.tmp')
        tmp.write_text(json.dumps(report, indent=2, default=str, allow_nan=False), encoding='utf-8')
        tmp.replace(report_path)

    class Capture(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                report['loader_messages'].append(self.format(record))
    handler = Capture()
    logging.getLogger().addHandler(handler)

    def rev(path):
        try: return subprocess.check_output(['git','rev-parse','HEAD'], cwd=path, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.SubprocessError): return 'unknown'

    def test(name, fn, required=True):
        entry = {'name': name, 'required': required, 'status': 'RUNNING'}
        report['checks'].append(entry); flush()
        try:
            entry['metrics'] = fn(); entry['status'] = 'PASS'
        except Exception:
            entry['status'] = 'FAIL'; entry['traceback'] = traceback.format_exc()
            print(entry['traceback'], flush=True)
        flush(); print(f"{name}: {entry['status']}", flush=True)

    flush()
    try:
        comfy_root = args.comfy_root.resolve()
        ext = (args.extension or comfy_root/'custom_nodes'/'ComfyUI-OFTv2').resolve()
        if not (comfy_root/'comfy'/'lora.py').is_file(): raise FileNotFoundError('Invalid ComfyUI root')
        if not (ext/'__init__.py').is_file(): raise FileNotFoundError('Install ComfyUI-OFTv2 or specify its directory with --extension')
        # Comfy's CLI parsing must see its arguments, not those of this test.
        sys.path[:0] = [str(comfy_root), str(ROOT/'src')]
        sys.argv = [str(comfy_root/'main.py'), '--cpu']
        import torch
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.lora as cl
        import comfy.model_base
        import comfy.weight_adapter
        import comfy.model_patcher
        from fizgig.oftv2.rotation import OFTv2Rotation
        from fizgig.oftv2.serialization import save_adapters
        from safetensors.torch import load_file
        report.update(torch=str(torch.__version__), comfy_commit=rev(comfy_root), extension_commit=rev(ext), fizgig_commit=rev(ROOT))
        # Execute the real extension's registration, in this test process only.
        spec = importlib.util.spec_from_file_location('oftv2_gate_plugin', ext/'__init__.py', submodule_search_locations=[str(ext)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        cls = mod.OFTv2Adapter
        assert cls in comfy.weight_adapter.adapters, 'extension did not register its adapter class'
        util = sys.modules['oftv2_gate_plugin.node.oftv2_loader'].OFTRotationUtil
        torch.set_num_threads(2); torch.set_float32_matmul_precision('highest'); torch.manual_seed(793)
        d, f = 64, 128
        shapes = {'q':(d,d), 'k':(d,d), 'v':(d,d), 'o':(d,d), 'ffn_up_gate':(2*f,d), 'ffn_down':(d,f)}
        prefix = 'diffusion_model.layers.0.proj.'
        weights = {k:torch.randn(*shape)*.1 for k,shape in shapes.items()}
        rotations = {k:OFTv2Rotation(shape[1],16) for k,shape in shapes.items()}
        with torch.no_grad():
            for r in rotations.values(): r.weight.normal_(0,.03)
        fused_key = prefix+'qkv.weight'
        fused = {fused_key:torch.cat([weights[k] for k in ('q','k','v')])}
        fused.update({prefix+k+'.weight':weights[k] for k in ('o','ffn_up_gate','ffn_down')})

        def rotation_reference():
            errors=[]
            for r in rotations.values():
                expected = util(r.weight.detach().clone(),r.block_size).get_rotation_matrix()
                torch.testing.assert_close(r.rotation(),expected,atol=2e-6,rtol=2e-6)
                errors.append((r.rotation()-expected).abs().max().item())
            return {'max_abs_error':max(errors)}
        test('actual_extension_rotation_reference',rotation_reference)

        # Tiny state dictionary, actual model-family dispatch. No real MOSS weights or inference server needed.
        class TinyMOSS(comfy.model_base.MOSSImage):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.model_config = SimpleNamespace(unet_config={})
            def state_dict(self,*a,**kw): return fused
        def make_patches():
            key_map = cl.model_lora_keys_unet(TinyMOSS(), {})
            for i,k in enumerate(('q','k','v')):
                assert key_map.get(prefix+k)==(fused_key,(0,i*d,d)), (k,key_map.get(prefix+k))
            for k in ('o','ffn_up_gate','ffn_down'):
                assert key_map.get(prefix+k)==prefix+k+'.weight', (k,key_map.get(prefix+k))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'test.safetensors'
                save_adapters(path,{prefix+k:r for k,r in rotations.items()})
                loaded = load_file(str(path))
            patches = cl.load_lora(loaded,key_map)
            assert len(patches)==6 and all(isinstance(v,cls) for v in patches.values()), list(patches)
            assert set().union(*(v.loaded_keys for v in patches.values())) == set(loaded)
            return patches
        patches = None
        def mapping():
            nonlocal patches
            patches = make_patches()
            return {'patch_keys': [str(k) for k in patches], 'adapter_count':len(patches)}
        test('actual_comfy_moss_key_mapping_and_safetensors_load',mapping)

        def patch_cases(hook=False, lowvram=False):
            if patches is None: raise RuntimeError('key mapping/load test failed')
            errors={}
            for s in (0.,.5,1.,1.5):
                for key,w in fused.items():
                    entries=[]
                    for target,patch in patches.items():
                        if isinstance(target,tuple): dest,offset=target
                        else: dest,offset=target,None
                        if dest==key: entries.append((s,patch,1.,offset,None))
                    assert len(entries)==(3 if key==fused_key else 1)
                    if key==fused_key:
                        expected=torch.cat([rotations[k].merged_weight(weights[k],s) for k in ('q','k','v')])
                    else:
                        k=key[len(prefix):-len('.weight')]
                        expected=rotations[k].merged_weight(weights[k],s)
                    if lowvram:
                        got=comfy.model_patcher.LowVramPatch(key,{key:entries})(w.clone())
                    else:
                        kwargs={'original_weights':{key:[(w,lambda x,**kw:x)]}} if hook else {}
                        got=cl.calculate_weight(entries,w.clone(),key,**kwargs)
                    torch.testing.assert_close(got,expected,atol=3e-6,rtol=3e-6)
                    errors[f'{key}:{s}']=(got-expected).abs().max().item()
                    if s and torch.equal(got,w): raise AssertionError(f'nonzero strength did not change {key}')
                    x=torch.randn(2,w.shape[-1]); torch.testing.assert_close(torch.nn.functional.linear(x,got),torch.nn.functional.linear(x,expected),atol=1e-5,rtol=1e-5)
            return {'max_abs_weight_error':max(errors.values()),'cases':len(errors)}
        test('actual_comfy_ordinary_patch_strengths',patch_cases)
        test('actual_comfy_low_vram_patch_strengths',lambda:patch_cases(lowvram=True))
        # Diagnostic only: hooks/composition are explicitly out of basic v1 scope.
        test('optional_original_weights_hook_argument',lambda:patch_cases(hook=True),required=False)
        report['status']='PASS_BASIC_LOADER' if all(e['status']=='PASS' for e in report['checks'] if e['required']) else 'FAIL'
    except BaseException:
        report['status']='FAIL'; report['traceback']=traceback.format_exc(); print(report['traceback'],flush=True)
    finally:
        logging.getLogger().removeHandler(handler); flush()
        print(f"{report['status']} — report: {report_path}",flush=True)
    return 0 if report['status']=='PASS_BASIC_LOADER' else 1

if __name__=='__main__': raise SystemExit(main())
