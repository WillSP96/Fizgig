"""R4B experimental policy. Keep unqualified configurations explicit, no silent precision downgrade."""
import math

from .source import checkpoint_provenance

__all__ = ["LEGACY_SETTINGS", "checkpoint_provenance", "validate_options"]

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
