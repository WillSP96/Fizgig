"""OFTv2 feasibility gate. Real Fizgig model, quantizer and offloader, no user images."""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true', help='CPU reference only; does not qualify GPU')
    parser.add_argument('--model', type=Path, help='Optional actual MOSS Base checkpoint, full-size GPU gate')
    parser.add_argument('--swap', type=int, default=36, help='Full model classic swap count (default 36)')
    parser.add_argument('--block-size', type=int, choices=(8,16,32,64), default=16)
    parser.add_argument('--report', type=Path, default=Path('oftv2_train_report.json'))
    args = parser.parse_args()
    args.report = args.report.resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': 1, 'status': 'RUNNING', 'checks': [], 'python': sys.version,
              'platform': platform.platform(), 'full_model': args.model is not None,
              'block_size': args.block_size, 'requested_swap': args.swap}

    def flush():
        tmp = args.report.with_suffix(args.report.suffix + '.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=str), encoding='utf-8')
        tmp.replace(args.report)

    def run(name, fn):
        print(f'\n--- {name} ---', flush=True)
        entry = {'name': name, 'status': 'RUNNING'}
        report['checks'].append(entry)
        flush()
        start = time.perf_counter()
        try:
            entry['metrics'] = fn()
            entry['status'] = 'PASS'
        except BaseException:
            entry['status'] = 'FAIL'
            entry['traceback'] = traceback.format_exc()
            print(entry['traceback'], flush=True)
            raise
        finally:
            entry['seconds'] = round(time.perf_counter() - start, 3)
            flush()
            print(f"{name}: {entry['status']} ({entry['seconds']} s)", flush=True)

    flush()
    try:
        import torch
        from torch import nn
        from fizgig.families import quant
        from fizgig.families.lora import FamilyLoRA, TRAINABLE, LoRALinear
        from fizgig.families.moss_image import MOSS_IMAGE
        from fizgig.moss_image.model import MOSSImageDiT
        from fizgig.modules.offloading import _streamed_linears
        from fizgig.oftv2.rotation import OFTv2Rotation
        from fizgig.training.ema import EMAWeights
        from fizgig.oftv2.serialization import save_adapters, load_adapters
        from safetensors.torch import load_file
        import tempfile
        logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        device = torch.device('cpu' if args.cpu else 'cuda:0')
        report.update(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(), device=str(device))
        try:
            report['commit'] = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
        except (OSError, subprocess.SubprocessError):
            report['commit'] = 'unknown'
        if not args.cpu:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable; use your Fizgig GPU Python environment')
            torch.cuda.set_device(device)
            report['gpu'] = torch.cuda.get_device_name(device)
            report['capability'] = list(torch.cuda.get_device_capability(device))
            report['total_vram_mib'] = round(torch.cuda.get_device_properties(device).total_memory/2**20, 1)
            report['initial_free_vram_mib'] = round(torch.cuda.mem_get_info(device)[0]/2**20, 1)
        try:
            import psutil
            report['initial_available_ram_mib'] = round(psutil.virtual_memory().available/2**20,1)
        except ImportError:
            pass
        if args.cpu and args.model:
            raise ValueError('--model is GPU-only')
        flush()
        driver = MOSS_IMAGE.load_driver()
        driver.set_options({})

        def synchronize():
            if device.type == 'cuda': torch.cuda.synchronize(device)

        def peak():
            synchronize()
            if device.type == 'cuda':
                return {'peak_allocated_mib': round(torch.cuda.max_memory_allocated(device)/2**20, 1),
                        'peak_reserved_mib': round(torch.cuda.max_memory_reserved(device)/2**20, 1),
                        'free_vram_mib': round(torch.cuda.mem_get_info(device)[0]/2**20, 1)}
            return {}

        def reset_peak():
            if device.type == 'cuda':
                synchronize()
                torch.cuda.reset_peak_memory_stats(device)

        def finite(t, name):
            if not torch.isfinite(t).all().item(): raise AssertionError(f'nonfinite {name}')

        def unit():
            reset_peak()
            torch.manual_seed(141)
            # Actual MOSS projection dimensions; one rectangular projection, not a full model.
            base = nn.Linear(3072, 512, bias=False, dtype=torch.bfloat16).requires_grad_(False)
            quant._quantize_one(base, driver, 'int8', device)
            base.to(device)
            layer = LoRALinear(base)
            layer.home = device
            layer.add_oftv2_probe(args.block_size)
            r = layer.adapters[TRAINABLE]
            x = torch.randn(1, 64, 3072, device=device, dtype=torch.bfloat16)
            # Direct kernel capability check; upstream may legitimately fall back to float32.
            kernel = {'int_mm_direct': 'NOT TESTED'}
            try:
                from fizgig.modules.int8_train import _quant_per_token
                aq, _ = _quant_per_token(x.reshape(-1, x.shape[-1]))
                acc = torch._int_mm(aq, base.weight.t())
                synchronize()
                kernel['int_mm_direct'] = 'PASS'
                del acc, aq
            except Exception as exc:
                kernel = {'int_mm_direct': 'FALLBACK POSSIBLE', 'int_mm_error': str(exc)}
            y0 = base(x)
            torch.testing.assert_close(layer(x), y0, atol=0, rtol=0)
            # Compare actual int8 backward through the rotation to the BF16 dequantized weight's input gradient.
            g = torch.randn_like(y0)
            actual = torch.autograd.grad(layer(x), r.weight, g)[0]
            w = base.weight.to(x.dtype) * base._int8_wscale.reshape(-1,1).to(x.dtype)
            ref = torch.autograd.grad(torch.nn.functional.linear(r(x), w), r.weight, g)[0]
            finite(actual, 'INT8 generator gradient')
            if actual.abs().sum().item() == 0: raise AssertionError('zero gradient at identity')
            cosine = torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0).item()
            torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.02)
            if cosine < .999: raise AssertionError(f'gradient cosine {cosine}')
            opt = torch.optim.AdamW([r.weight], lr=5e-5, foreach=False)
            initial = base.weight.detach().clone()
            for _ in range(4): (layer(x).float().square().mean()/4).backward()
            opt.step()
            assert r.weight.abs().sum().item() > 0
            assert r.weight.dtype == torch.float32 and base.weight.grad is None
            torch.testing.assert_close(base.weight, initial, atol=0, rtol=0)
            return {'gradient_cosine': cosine, 'generator_gradient_norm': actual.norm().item(),
                    'parameters': r.weight.numel(), **kernel, **r.diagnostics(), **peak()}

        def frozen_digest(model):
            # Tiny models only: hash each frozen parameter so exact integrity can be verified after repeated swaps.
            h = hashlib.sha256()
            for name,p in model.named_parameters():
                if not p.requires_grad:
                    h.update(name.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            return h.hexdigest()

        def model_run(swap, full=False):
            reset_peak()
            torch.manual_seed(274)
            if full:
                if not args.model.exists(): raise FileNotFoundError('MOSS checkpoint path not found')
                model, actual = quant.load_base(driver, str(args.model), device, 'int8', swap, send_only=False)
                if actual != swap: raise AssertionError(f'requested {swap} swaps, got {actual}')
                latent_channels, text_dim, side = 128, 4096, 32  # 512x512 pixel equivalent (0.262 MP)
            else:
                latent_channels, text_dim, side = 16, 128, 4
                model = MOSSImageDiT(dim=128, ffn_dim=256, num_heads=4, num_layers=6,
                                     text_dim=text_dim, freq_dim=64, latent_channels=latent_channels)
                model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
                count = quant.quantize(model, driver, 'int8', device, store_device='cpu' if swap else None)
                assert count == 36, count
                if swap:
                    driver.enable_block_swap(model, swap, device, supports_backward=True)
                else:
                    quant.move(model, device)
            model.eval()
            model.enable_gradient_checkpointing(True)
            network = FamilyLoRA(model, driver, device=device)
            for name,w in network.wrapped.items():
                if name not in network.targets: continue
                w.add_oftv2_probe(args.block_size)
            params = network.parameters()
            adapters = {f'diffusion_model.{name}': w.adapters[TRAINABLE] for name,w in network.wrapped.items()}
            expected = 252 if full else 36
            assert len(adapters) == expected, len(adapters)
            assert len(params) == expected and all(p.is_floating_point() and p.dtype == torch.float32 and p.device == device for p in params)
            assert len({id(p) for p in params}) == len(params)
            assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params}
            for block in model.layers:
                streams = _streamed_linears(block)
                assert len(streams) == 6 and all(m.weight.dtype == torch.int8 for m in streams.values())
                assert not any('adapters' in n for n in streams)
            before = frozen_digest(model) if not full else None
            opt = torch.optim.AdamW(params, lr=5e-5, foreach=False)
            ema = EMAWeights(network, 0.99, on_cpu=True)
            gen = torch.Generator(device='cpu').manual_seed(245)
            losses, grad_norms, grad_arrays, weights = [], [], [], []
            count_steps = 1 if full else 2
            try:
                for step in range(count_steps):
                    for micro in range(4):
                        x = torch.randn(1,latent_channels,side,side,generator=gen).to(device)
                        cond = {'hidden_states': torch.randn(1,8,text_dim,generator=gen).to(device,torch.bfloat16)}
                        mask = torch.full((1,1,side,side), .2, device=device); mask[..., :side//2, :] = 1
                        loss, _ = driver.training_loss(model,x,cond,gen,loss_mask=mask)
                        finite(loss, 'loss')
                        (loss/4).backward()
                        synchronize()
                        if not all(p.device == device for p in params): raise AssertionError('OFTv2 moved off GPU')
                        val = loss.detach().item(); losses.append(val)
                        print(f'optimizer step {step+1}/{count_steps}, micro {micro+1}/4, loss={val:.6f}, {peak()}', flush=True)
                    norms = []
                    for p in params:
                        if p.grad is None: raise AssertionError('missing generator gradient')
                        finite(p.grad, 'generator gradient')
                        norms.append(p.grad.norm().item())
                    if min(norms) <= 0: raise AssertionError('zero generator gradient')
                    grad_norms.append(math.sqrt(sum(n*n for n in norms)))
                    if not full: grad_arrays.append(torch.cat([p.grad.detach().cpu().flatten() for p in params]))
                    opt.step(); ema.update(); opt.zero_grad(set_to_none=True)
                    if not full: weights.append(torch.cat([p.detach().cpu().flatten() for p in params]))
                ema.sync()
                assert ema.n == count_steps
                assert all(s.device.type == 'cpu' for s in ema.shadow)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                # Verify actual parameters changed, and raw/EMA round trip for the same state.
                for p in params: finite(p, 'packed parameter')
                if not all(p.abs().sum().item() > 0 for p in params): raise AssertionError('unchanged adapter')
                if swap:
                    for idx in list(model.offloader.futures): model.offloader.wait_for_block(idx)  # drain pending moves
                    synchronize()
                if before is not None and frozen_digest(model) != before: raise AssertionError('frozen base changed during swap')
                # Keep full checkpoint probe out of user folders; use temporary directory for only the small model.
                if not full:
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp)/'probe.safetensors'
                        save_adapters(path,adapters)
                        raw = [p.detach().cpu().clone() for p in params]
                        ema.swap_in()
                        try:
                            save_adapters(Path(tmp)/'ema.safetensors',adapters)
                            for p,s in zip(params,ema.shadow): torch.testing.assert_close(p.detach().cpu(),s,atol=0,rtol=0)
                        finally: ema.swap_out()
                        for p,t in zip(params,raw): torch.testing.assert_close(p.detach().cpu(),t,atol=0,rtol=0)
                        load_adapters(path,adapters)
                        assert len(load_file(str(path))) == expected
                diag = [r.diagnostics() for r in adapters.values()]
                metrics = {'layers': expected,'trainable_parameters': sum(p.numel() for p in params),
                           'losses': losses, 'gradient_norms': grad_norms,'optimizer_steps': count_steps,
                           'swap_blocks': swap, 'ema_on_cpu': ema.on_cpu, 'latent_shape': [1,latent_channels,side,side],
                           'max_diagnostics': {k:max(d[k] for d in diag) for k in diag[0]}, **peak()}
                return metrics, grad_arrays, weights
            finally:
                ema.sync()
                if getattr(ema, '_pool', None) is not None: ema._pool.shutdown(wait=True)
                if model.offloader is not None:
                    for idx in list(model.offloader.futures): model.offloader.wait_for_block(idx)
                    synchronize()
                    model.offloader.thread_pool.shutdown(wait=True)
                    model.disable_block_swap()

        run('int8_projection_identity_and_gradient', unit)
        def tiny():
            m, g, w = model_run(0)
            if args.cpu: return {'resident': m, 'swap': 'NOT RUN (CPU only)'}
            import gc
            gc.collect(); torch.cuda.empty_cache()
            s, sg, sw = model_run(4)  # six blocks, four swapped; exercises >half swapping
            # Same seed, weights, quantization and input sequence. Accept limited BF16 variation, not silent divergence.
            torch.testing.assert_close(torch.tensor(m['losses']), torch.tensor(s['losses']), atol=.005, rtol=.005)
            cosines=[]
            for a,b in zip(g,sg):
                c=torch.nn.functional.cosine_similarity(a,b,dim=0).item(); cosines.append(c)
                if c < .995: raise AssertionError(f'swap vs resident gradient cosine {c}')
                torch.testing.assert_close(a,b,atol=2e-4,rtol=.05)
            for a,b in zip(w,sw): torch.testing.assert_close(a,b,atol=3e-5,rtol=.05)
            return {'resident':m,'swapped':s,'swap_gradient_cosines':cosines}
        run('tiny_moss_int8_mask_accum4_ema_checkpoint_swap', tiny)
        if args.model:
            import gc
            gc.collect(); torch.cuda.empty_cache()
            run('full_moss_int8_025mp_accum4', lambda: model_run(args.swap, full=True)[0])
        report['status'] = 'CPU_REFERENCE_PASS' if args.cpu else ('PASS_FULL_MODEL_PROBE' if args.model else 'PASS_SYNTHETIC_GPU')
    except BaseException:
        report['status'] = 'FAIL'
        report['traceback'] = traceback.format_exc()
        print(report['traceback'], flush=True)
    finally:
        flush()
        print(f"\n{report['status']} — report: {args.report}", flush=True)
    return 0 if report['status'] != 'FAIL' else 1

if __name__ == '__main__':
    raise SystemExit(main())
