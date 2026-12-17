"""R4B experimental policy. Keep unqualified configurations explicit, no silent precision downgrade."""
import math
import json
from collections import Counter
from pathlib import Path

LEGACY_SETTINGS = dict(activation='int8', compute='bf16', scaled=False, targets='full', shared_qkv=False,
                       dropout=0., generator_cap=0., mask_prior=0.)


def validate_options(oft, precision, swap, masked, prior, activation, compute, scaled, targets, shared, dropout, cap):
    options = dict(activation=activation, compute=compute, scaled=bool(scaled), targets=targets,
                   shared_qkv=bool(shared), dropout=float(dropout), generator_cap=float(cap), mask_prior=float(prior or 0.))
    changed = {k:v for k,v in options.items() if v != LEGACY_SETTINGS[k]}
    if not oft:
        if set(changed) - {'mask_prior'}:
            raise ValueError('R4B options require OFTv2')
        return {}
    if activation not in ('int8','bf16') or compute not in ('bf16','fp32') or targets not in ('full','attention'):
        raise ValueError('Invalid OFTv2 R4B mode')
    if not (0 <= options['dropout'] < 1 and 0 <= options['generator_cap'] <= .25 and math.isfinite(options['mask_prior']) and options['mask_prior'] >= 0):
        raise ValueError('Invalid dropout, effective generator Frobenius cap or prior weight')
    if prior and not masked:
        raise ValueError('Masked prior requires masked training')
    if shared and dropout:
        raise ValueError('Shared QKV with independent dropout draws is not qualified')
    if activation == 'bf16' and precision != 'int8':
        raise ValueError('OFTv2 activation override applies only to explicit INT8 weights')
    production = compute == 'fp32' and not (shared or scaled or dropout or cap)
    if changed and not production and (precision == 'auto' or swap < 0):
        raise ValueError('Experimental R4B settings require explicit precision and block swap; planner not calibrated')
    # Omit unchanged defaults to preserve legacy state contracts. A change must never silently disappear on resume.
    return changed


def checkpoint_provenance(path):
    """Read only the safetensors header; no model allocation, no filename heuristic."""
    p=Path(path)
    if not p.is_file() or p.suffix.lower() != '.safetensors':
        raise ValueError('OFTv2 requires a single original BF16 safetensors checkpoint')
    with p.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 2 <= n <= min(64*1024**2,p.stat().st_size-8):
            raise ValueError('Invalid safetensors header')
        header=json.loads(f.read(n))
    counts=Counter(); weights=0
    for k,v in header.items():
        if k=='__metadata__':continue
        if k.endswith(('.comfy_quant','.weight_scale','.input_scale')):
            raise ValueError('Prequantized MOSS source is prohibited for OFTv2; use original BF16 (not decoded ConvRot)')
        if k.endswith('.comfy_attention.config') or k in ('rope.bands','diffusion_model.rope.bands','model.diffusion_model.rope.bands'):
            continue
        dtype=v['dtype']; counts[dtype]+=1
        if dtype not in ('BF16','F32'):
            raise ValueError(f'Expected original BF16 source, found {dtype}: {k}')
        if k.endswith('.weight') and len(v['shape'])==2:
            weights+=int(dtype=='BF16')
    if not weights:raise ValueError('No BF16 matrix weights found')
    return {'path':str(p.resolve()),'bytes':p.stat().st_size,'source_dtype_counts':dict(counts),'bf16_matrices':weights,'prequantized':False}
