"""OFTv2 planning, GiB. Measurements on one Ampere 8 GiB card, not universal fits."""
from __future__ import annotations
import json
import math
from pathlib import Path

BLOCKS = 42
MAX_SWAP = 40
BLOCK_SIZES = (8, 16, 32, 64)
NORMAL_MARGIN = .65
MARGINAL_MARGIN = .35  # explicit trials only, never automatic promotion
QUALIFIED_MAX_MP = 1.982464
LABEL = 'OFTv2 (experimental)'


def parameter_count(block_size):
    if block_size not in BLOCK_SIZES:
        raise ValueError('Invalid OFTv2 block size')
    return BLOCKS * (5 * 3072 + 8192) * (block_size - 1) // 2


def components(precision, swap, mp, block_size):
    """Mixed-bucket upper-envelope estimate; component split is a model, not measured attribution.
    Full checkpointing, batch one, AdamW, CPU EMA, no previews. Reserve overhead is
    fitted to the mixed-bucket report. No memory credit for smaller adapters yet.
    """
    if precision not in ('int8', 'bf16') or type(swap) is not int or not 0 <= swap <= MAX_SWAP:
        raise ValueError('Invalid OFTv2 precision/swap')
    if not math.isfinite(mp) or mp <= 0:
        raise ValueError('Invalid OFTv2 megapixels')
    params = parameter_count(block_size)
    # 4.541 reserved at 1.049 MP / 36, 6.688 at 1.982 MP / 40.
    # 2.77 GiB/MP and .11 GiB/resident block envelope both mixed anchors.
    baseline = max(2.4, 4.55 + 2.8 * (mp - 1.048576))
    return {'mixed_anchor': baseline,
            'resident_delta': (36 - swap) * .11,
            'precision_delta': ((BLOCKS - swap) * .106 + .5) if precision == 'bf16' else 0.,
            'adapter_delta': max(0, params - parameter_count(16)) * 32 / 2**30,
            'device_overhead': .30}


def estimate(precision, swap, mp, block_size):
    return sum(components(precision, swap, mp, block_size).values())


def safety_margin(card_gib, precision, mp, block_size):
    # Outside the measured domain use extra uncertainty, not a claim of calibration.
    return max(NORMAL_MARGIN, .05 * card_gib) + (.35 if precision == 'bf16' or mp > 2 or block_size != 16 else 0.)


def candidates(precision, swap, mp, block_size, free_gib, card_gib, *, native_bf16=None, int8_ok=None):
    """Fitting candidates in policy order. Unknown capability is provisional, not certified.
    Favor resident BF16 on roomy cards as a fidelity-first policy, otherwise INT8.
    User-specified precision/swap are never changed.
    """
    if precision not in ('auto', 'int8', 'bf16') or type(swap) is not int or not -1 <= swap <= MAX_SWAP:
        raise ValueError('OFTv2 supports Auto/INT8/BF16 and classic swap Auto or 0–40')
    parameter_count(block_size)
    if not math.isfinite(mp) or mp <= 0:
        raise ValueError('Invalid OFTv2 megapixels')
    if native_bf16 is False:
        raise ValueError('OFTv2 requires native BF16 for the current training path (including INT8 backward)')
    if not math.isfinite(card_gib) or card_gib <= 0 or not math.isfinite(free_gib) or not 0 < free_gib <= card_gib + .01:
        raise ValueError('OFTv2 Auto requires valid GPU capacity/free memory')
    if precision == 'int8' and int8_ok is False:
        raise ValueError('Optimized INT8 kernel unavailable; select BF16 or Auto')
    ps = [precision] if precision != 'auto' else (['int8', 'bf16'] if int8_ok is not False else ['bf16'])
    result = []
    for p in ps:
        start = (40 if mp > 1.1 else 36) if card_gib <= 10 and p == 'int8' else 0
        for n in ([swap] if swap >= 0 else range(start, MAX_SWAP+1)):
            need = estimate(p,n,mp,block_size); margin = safety_margin(card_gib,p,mp,block_size)
            if need + margin <= free_gib:
                result.append((p,n,need,margin))
    # BF16 resident with additional room is a policy preference, not a speed claim.
    if precision == 'auto' and card_gib >= 16:
        result.sort(key=lambda t: (0 if t[0]=='bf16' and t[1]==0 and t[2]+t[3]+1<=free_gib else 1 if t[0]=='int8' else 2, t[1]))
    return result


def plan(precision, swap, mp, block_size, free_gib, card_gib, resume=None, *, native_bf16=None, int8_ok=None, measured=()):
    """Resume pins old precision/swap; never silently changes numerical mode on resume.
    Optional verified local measurements rank already fitting candidates only. They may
    increase predicted demand, never reduce the conservative estimate.
    """
    if precision not in ('auto', 'int8', 'bf16') or type(swap) is not int or not -1 <= swap <= MAX_SWAP:
        raise ValueError('OFTv2 supports Auto/INT8/BF16 and classic swap Auto or 0–40')
    parameter_count(block_size)
    if resume:
        settings = json.loads((Path(resume)/'training_state.json').read_text(encoding='utf-8'))['oftv2']['settings']
        p,n=settings['precision'],settings['swap']
        if p not in ('int8','bf16') or type(n) is not int or not 0<=n<=MAX_SWAP:
            raise ValueError('Invalid saved OFTv2 memory plan')
        if precision not in ('auto',p) or swap not in (-1,n):
            raise ValueError('OFTv2 full resume requires original precision and swap; use weight-only restart to change them')
        if native_bf16 is False or (p=='int8' and int8_ok is False):
            raise ValueError('Saved OFTv2 precision is unsupported on this device; use weight-only restart')
        return p,n,'restored resolved memory plan from saved state'
    if native_bf16 is False or (precision=='int8' and int8_ok is False):
        raise ValueError('Requested OFTv2 precision unsupported on this device; requires native BF16 and a working INT8 kernel for INT8')
    if precision != 'auto' and swap >= 0:
        return precision,swap,f'explicit swap; estimated {estimate(precision,swap,mp,block_size):.2f} GiB (unqualified estimate; manual override, verify free memory)'
    fits=candidates(precision,swap,mp,block_size,free_gib,card_gib,native_bf16=native_bf16,int8_ok=int8_ok)
    # Profile is only a hint for the same scope. Filter records before ranking.
    known={(x['precision'],x['swap']):x for x in measured}
    fits=[(p,n,max(need,known.get((p,n),{}).get('demand_gib',0.)),margin) for p,n,need,margin in fits]
    fits=[t for t in fits if t[2]+t[3]<=free_gib]
    if fits:
        p,n,need,margin=fits[0]
        local=[t for t in fits if (t[0],t[1]) in known]
        # Never trade precision automatically on a sub-3% timing difference; require
        # a measured policy baseline as reference. Prefer default on ties.
        hint=''
        if precision=='auto' and (p,n) in known and local:
            fastest=min(local,key=lambda t:known[(t[0],t[1])]['seconds_per_step'])
            if known[(fastest[0],fastest[1])]['seconds_per_step'] < .97*known[(p,n)]['seconds_per_step']:
                p,n,need,margin=fastest;hint='; local calibration speed candidate'
        return p,n,(f'OFTv2 provisional mixed-bucket estimate {need:.2f} GiB + {margin:.2f} GiB headroom; '
                    f'{free_gib:.2f} GiB free at {mp:.3f} MP{hint}')
    p='bf16' if precision=='bf16' or int8_ok is False else 'int8'
    n=MAX_SWAP if swap<0 else swap
    need=estimate(p,n,mp,block_size)
    raise ValueError(f'OFTv2 Auto cannot estimate a safe fit: {p}, {n} swapped, {need:.2f} GiB + '
                     f'{safety_margin(card_gib,p,mp,block_size):.2f} GiB headroom, {free_gib:.2f} GiB free. '
                     'Lower resolution, close other GPU applications, or explicitly choose precision and swap at your own risk.')


def attention_reserve(mp, backend, strict):
    """Conservative uncalibrated headroom for math SDPA; explicit placement is an override."""
    return max(.65, .65 * (mp / .262144)**2) if backend == 'math' or (strict and backend == 'auto') else 0.0
