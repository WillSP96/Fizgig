"""OFTv2 policy and strict epoch-boundary state contract."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import torch


def validate(family, block_size, precision, swap, optimizer, ema, compile_blocks, init, resume, unsupported):
    if family != 'moss_image':
        raise ValueError('OFTv2 currently supports MOSS-Image Base only')
    if block_size not in (8, 16, 32, 64):
        raise ValueError('OFTv2 block size must be 8, 16, 32 or 64')
    if precision not in ('auto', 'int8', 'bf16') or not -1 <= swap <= 40:
        raise ValueError('OFTv2 requires Auto/int8/bf16 and classic swap Auto (-1) or 0–40 (no NF4)')
    if optimizer.lower() not in ('adamw', 'adamw8bit', 'muon', 'adafactor', 'prodigy'):
        raise ValueError('OFTv2 optimizer must be AdamW, AdamW8bit, Muon, fixed-rate Adafactor or experimental Prodigy')
    if str(ema).lower().startswith('short') or not 0 <= float(ema or 0) < 1:
        raise ValueError('OFTv2 EMA must be numeric in [0, 1); short-run mode is unsupported')
    if compile_blocks not in ('off', 'auto', False):
        raise ValueError('OFTv2 does not yet support compiled blocks')
    if init and resume:
        raise ValueError('Choose weight-only initialization OR full state resume, not both')
    enabled = [name for name, value in unsupported.items() if value]
    if enabled:
        raise ValueError('Unsupported OFTv2 options: ' + ', '.join(enabled))


def file_identity(path, *, content=False):
    p = Path(path).resolve(strict=True)
    if not p.is_file():
        raise ValueError(f'OFTv2 requires a single-file checkpoint/config: {p}')
    if content:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return {'size': p.stat().st_size, 'sha256': h.hexdigest()}
    st = p.stat()
    # Fast base identity, intentionally not a cryptographic fingerprint of the 10GB file.
    return {'path': str(p), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def contract(net, **settings):
    # Older OFTv2 runs always used every token. Keep that contract byte-compatible.
    if settings.get("background_kept") == 1.0:
        del settings["background_kept"]
    adapters = net.unique_oftv2_adapters() if hasattr(net, "unique_oftv2_adapters") else net.oftv2_adapters()
    if not adapters or len(adapters) != len(net.parameters()):
        raise ValueError('OFTv2 parameter layout is empty or inconsistent')
    if [id(m.weight) for m in adapters.values()] != [id(p) for p in net.parameters()]:
        raise ValueError('OFTv2 parameter order mismatch')
    options = getattr(net, 'oftv2_options', {})
    from .r4b import LEGACY_SETTINGS
    for k,v in options.items():
        if k in settings and settings[k] != v:
            raise ValueError('OFTv2 contract disagrees with network: ' + k)
        if v != LEGACY_SETTINGS[k]:
            settings[k] = v
    return {'schema': 1, 'network_type': 'oftv2', 'rotation': 'scaled_neumann5' if options.get('scaled') else 'unscaled_neumann5',
            'block_size': net.oftv2_block_size,
            'parameters': [[k, list(m.weight.shape)] for k, m in adapters.items()],
            'settings': json.loads(json.dumps(settings, sort_keys=True))}


def validate_resume(meta, expected, optimizer, ema, state_dir, arch):
    saved = meta.get('oftv2')
    # Old production checkpoints used standard loading and automatic attention. Never infer a new mode.
    if isinstance(saved, dict) and isinstance(saved.get('settings'), dict) and 'loader' in expected['settings'] and 'loader' not in saved['settings']:
        saved = {**saved, 'settings': {**saved['settings'], 'loader': 'standard', 'attention': 'auto', 'deterministic': False}}
    if isinstance(saved, dict) and isinstance(saved.get('settings'), dict):
        from .r4b import LEGACY_SETTINGS
        saved = {**saved, 'settings': {**{k:v for k,v in LEGACY_SETTINGS.items() if k in expected['settings']}, **saved['settings']}}
    if meta.get('architecture') != arch or saved != expected:
        raise ValueError('OFTv2 full resume requires the same base, dataset configuration, targets and training settings; use --oftv2_init_weights to restart')
    if meta.get('optimizer') != optimizer.__class__.__name__:
        raise ValueError('OFTv2 optimizer mismatch')
    epoch, step = meta.get('epoch'), meta.get('global_step')
    settings = expected['settings']
    if type(epoch) is not int or not 0 < epoch < settings['epochs'] or step != epoch * settings['steps_per_epoch']:
        raise ValueError('OFTv2 resume requires a completed non-final epoch with matching step count')
    if not isinstance(meta.get('oftv2_scheduler'), dict):
        raise ValueError('Missing OFTv2 scheduler state')
    updates = epoch * math.ceil(settings['steps_per_epoch'] / settings['accum'])
    if meta['oftv2_scheduler'].get('last_epoch') != updates:
        raise ValueError('OFTv2 scheduler step mismatch')
    root = Path(state_dir)
    if not (root / 'rng.pt').is_file() or (root / 'ema.pt').is_file() != (ema is not None):
        raise ValueError('OFTv2 RNG or EMA state missing/incompatible')
    if ema is not None:
        sd = torch.load(root / 'ema.pt', map_location='cpu', weights_only=True)
        if sd.get('n') != updates or sd.get('decay') != ema.decay or len(sd.get('shadow', [])) != len(ema.params):
            raise ValueError('OFTv2 EMA configuration/step mismatch')
        for t, p in zip(sd['shadow'], ema.params):
            if t.shape != p.shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError('Invalid OFTv2 EMA tensor')


def optimizer_moments(entry):
    """Inspect flat and BNB 0.50+ nested formats without mutating the load payload."""
    if not isinstance(entry, dict):
        raise ValueError('Invalid OFTv2 optimizer entry')
    if '__bnb_optimizer_quant_state__' not in entry:
        return entry
    nested = entry['__bnb_optimizer_quant_state__']
    if not isinstance(nested, dict) or not nested or set(nested).intersection(entry):
        raise ValueError('Invalid or ambiguous OFTv2 quantized optimizer state')
    return {**entry, **nested}


def _validate_groups(sd, optimizer):
    """The OFTv2 writer packs unique parameters consecutively in contract order."""
    if not isinstance(sd, dict) or not isinstance(sd.get("state"), dict) or not sd["state"]:
        raise ValueError("Invalid OFTv2 optimizer state")
    groups = sd.get("param_groups")
    if not isinstance(groups, list) or len(groups) != len(optimizer.param_groups):
        raise ValueError("OFTv2 optimizer group mismatch")

    dynamic = {"params", "lr", "initial_lr"}
    if optimizer.__class__.__name__ == "Prodigy":
        dynamic.update(("d", "d_max", "d_numerator", "d_denom", "d_hat", "k"))
    offset = 0
    for saved, current in zip(groups, optimizer.param_groups, strict=True):
        end = offset + len(current["params"])
        ids = saved.get("params") if isinstance(saved, dict) else None
        if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
                or ids != list(range(offset, end))):
            raise ValueError("OFTv2 optimizer parameter order mismatch")
        offset = end
        # Older AdamW writers predate the explicit flag. PyTorch restores it as True.
        if optimizer.__class__.__name__ == "AdamW" and current.get("decoupled_weight_decay") is True:
            saved = {"decoupled_weight_decay": True, **saved}
        if set(saved) - dynamic != set(current) - dynamic:
            raise ValueError("OFTv2 optimizer hyperparameter keys changed")
        for key in current.keys() - dynamic:
            if type(saved[key]) is not type(current[key]) or saved[key] != current[key]:
                raise ValueError(f"OFTv2 optimizer hyperparameter changed: {key}")
        if "lr" in current:
            rate = saved.get("lr")
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
                raise ValueError("Invalid OFTv2 saved LR")
            # The scheduled rate can differ from a fresh optimizer's base rate.
            if "initial_lr" in saved and saved["initial_lr"] != current.get("initial_lr", current["lr"]):
                raise ValueError("OFTv2 optimizer initial LR changed")
    states = sd["state"]
    if any(type(i) is not int for i in states) or set(states) != set(range(offset)):
        raise ValueError("OFTv2 optimizer parameter identity mismatch")


def _validate_quantized_moments(entry, p):
    for j in (1, 2):
        qmap, scale = entry.get(f'qmap{j}'), entry.get(f'absmax{j}')
        if (not torch.is_tensor(qmap) or qmap.shape != (256,) or not qmap.is_floating_point()
                or not torch.is_tensor(scale) or scale.ndim != 1 or not 0 < scale.numel() <= p.numel()
                or not scale.is_floating_point() or (scale < 0).any()):
            raise ValueError('Invalid OFTv2 quantization map or scales')
    if entry['absmax1'].shape != entry['absmax2'].shape:
        raise ValueError('OFTv2 quantization scale shape mismatch')
    if (entry["qmap2"] < 0).any():
        raise ValueError("Negative OFTv2 second-moment quantization map")



def validate_optimizer_state(sd, optimizer, expected_updates=None):
    if optimizer.__class__.__name__ in ('BatchedMuon', 'Adafactor', 'Prodigy'):
        return validate_extra_optimizer_state(sd, optimizer, expected_updates)
    _validate_groups(sd, optimizer)
    bnb = optimizer.__class__.__name__ == 'AdamW8bit'
    keys = ('state1', 'state2') if bnb else ('exp_avg', 'exp_avg_sq')
    for group, current in zip(sd["param_groups"], optimizer.param_groups, strict=True):
        for i, p in zip(group['params'], current['params'], strict=True):
            entry = sd["state"][i]
            if bnb:
                entry = optimizer_moments(entry)
            elif not isinstance(entry, dict):
                raise ValueError("Invalid OFTv2 AdamW entry")
            else:
                required = {"step", *keys}
                if current.get("amsgrad"):
                    required.add("max_exp_avg_sq")
                if set(entry) != required:
                    raise ValueError("Invalid OFTv2 AdamW state keys")
            if not all(k in entry for k in keys):
                raise ValueError('Missing OFTv2 optimizer moments')
            moments = [entry[k] for k in keys]
            if any(not torch.is_tensor(t) or t.shape != p.shape for t in moments):
                raise ValueError('OFTv2 optimizer moment shape mismatch')
            if moments[0].dtype != moments[1].dtype or moments[0].dtype not in ((torch.float32, torch.uint8) if bnb else (torch.float32,)):
                raise ValueError('OFTv2 optimizer moment dtype mismatch')
            if moments[0].dtype == torch.uint8:
                _validate_quantized_moments(entry, p)
            elif (moments[1] < 0).any():
                raise ValueError("Negative OFTv2 second moment")
            if not bnb and current.get("amsgrad"):
                maximum = entry["max_exp_avg_sq"]
                if (not torch.is_tensor(maximum) or maximum.shape != p.shape
                        or maximum.dtype != torch.float32 or (maximum < moments[1]).any()):
                    raise ValueError("Invalid OFTv2 AMSGrad maximum")
            step = entry.get('step')
            if torch.is_tensor(step):
                if step.numel() != 1:
                    raise ValueError('Invalid OFTv2 optimizer step')
                step = step.item()
            if (type(step) not in (int, float) or not math.isfinite(step) or step < 1
                    or int(step) != step or (expected_updates is not None and step != expected_updates)):
                raise ValueError('Invalid OFTv2 optimizer step')
            for t in entry.values():
                if torch.is_tensor(t) and t.is_floating_point() and not torch.isfinite(t).all():
                    raise ValueError('Nonfinite OFTv2 optimizer state')


def prepare_gradients(params, pending, accum, max_grad_norm):
    """Average all objectives over the actual window before clipping or stepping."""
    if not 0 < pending <= accum:
        raise ValueError("Invalid OFTv2 accumulation window")
    if any(p.grad is None for p in params):
        raise RuntimeError("Missing OFTv2 gradient")
    if pending < accum:
        for p in params:
            p.grad.mul_(accum / pending)
    # Disabling clipping must not disable the nonfinite check.
    return torch.nn.utils.clip_grad_norm_(params, max_grad_norm or math.inf, error_if_nonfinite=True)


def check_rotation_health(net):
    diagnostics = [m.diagnostics() for m in net.oftv2_adapters().values()]
    metrics = {k: max(d[k] for d in diagnostics) for k in diagnostics[0]}
    if not all(math.isfinite(v) for d in diagnostics for v in d.values()):
        raise RuntimeError('Nonfinite OFTv2 rotation; refusing to save')
    if metrics['max_generator_frobenius'] >= .5 or metrics['max_orthogonality_frobenius'] > .005:
        raise RuntimeError('OFTv2 numerical health threshold exceeded; refusing to save: ' + str(metrics))
    return metrics


def restore_schedule(scheduler, optimizer, meta):
    sd = meta['oftv2_scheduler']
    rates = sd.get('_last_lr', [])
    if len(rates) != len(optimizer.param_groups) or not all(math.isfinite(v) and v >= 0 for v in rates):
        raise ValueError('Invalid OFTv2 scheduler rates')
    scheduler.load_state_dict(sd)
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate


def dataset_identity(group):
    """Fast stat fingerprint of the cache/masks used for this run (not image content hashes)."""
    paths = set()
    for ds in group.datasets:
        for items in ds.batch_manager.buckets.values():
            for item in items:
                for attr in ('latent_cache_path', 'text_encoder_output_cache_path', 'mask_path'):
                    path = getattr(item, attr, None)
                    if path:
                        paths.add(str(Path(path).resolve()))
    entries = [file_identity(p) for p in sorted(paths)]
    return {'files': len(entries), 'sha256_of_stats': hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}


def validate_optimizer_configuration(optimizer, requested):
    kinds = {'adamw':'AdamW', 'adamw8bit':'AdamW8bit', 'muon':'BatchedMuon', 'adafactor':'Adafactor', 'prodigy':'Prodigy'}
    kind = optimizer.__class__.__name__
    if kind != kinds.get(requested.lower()):
        raise ValueError('OFTv2 optimizer class mismatch; no fallback allowed')
    for g in optimizer.param_groups:
        if kind == 'Adafactor' and (g.get('relative_step') is not False or g.get('scale_parameter') is not False
                                    or g.get('warmup_init') or g.get('beta1') is not None):
            raise ValueError('OFTv2 Adafactor requires fixed LR, no warmup or first moment')
        if kind == 'Prodigy' and (g.get('fsdp_in_use') or g.get('slice_p') != 1 or g['betas'][0] <= 0):
            raise ValueError('OFTv2 Prodigy requires slice_p=1, beta1>0 and no FSDP')


def validate_extra_optimizer_state(sd, optimizer, expected_updates):
    """Validate packed Muon, Adafactor and Prodigy checkpoints."""
    _validate_groups(sd, optimizer)
    kind = optimizer.__class__.__name__
    states = sd["state"]
    for saved, current in zip(sd["param_groups"], optimizer.param_groups, strict=True):
        if kind == "Prodigy":
            fields = ("d", "d_max", "d_numerator", "d_denom", "d_hat")
            if (type(saved.get("k")) is not int or saved["k"] != expected_updates
                    or any(type(saved.get(k)) not in (int, float) or not math.isfinite(saved[k]) for k in fields)
                    or saved["d"] <= 0 or saved["d_max"] < saved["d"]):
                raise ValueError("Invalid Prodigy rate/counter state")
        for ident,p in zip(saved['params'],current['params']):
            e = states[ident]
            if not isinstance(e,dict) or p.ndim != 2 or p.dtype != torch.float32:
                raise ValueError('Invalid OFTv2 packed optimizer state')
            if kind == 'BatchedMuon':
                shapes={'momentum_buffer':(tuple(p.shape),)}
            elif kind == 'Adafactor':
                shapes={'exp_avg_sq_row':((p.shape[0],),), 'exp_avg_sq_col':((p.shape[1],),), 'RMS':((),)}
            else:
                shapes={'exp_avg':(tuple(p.shape),),'exp_avg_sq':(tuple(p.shape),),'s':((p.numel(),),),'p0':((),(p.numel(),))}
            step_keys=set() if kind=='BatchedMuon' else {'step'}
            if set(e) != set(shapes)|step_keys or (step_keys and e['step'] != expected_updates):
                raise ValueError('Invalid OFTv2 optimizer state keys/step')
            for k,allowed in shapes.items():
                t=e[k]
                if not torch.is_tensor(t) or tuple(t.shape) not in allowed or t.dtype != torch.float32 or not torch.isfinite(t).all():
                    raise ValueError('Invalid OFTv2 optimizer tensor: '+k)
                if (k.startswith('exp_avg_sq') or k=='RMS') and (t<0).any():
                    raise ValueError('Negative second moment or RMS')
