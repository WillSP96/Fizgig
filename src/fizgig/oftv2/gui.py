"""Small policy shared by the web form and launch planner. No torch import."""
from .planner import LABEL, BLOCK_SIZES


OPTIMIZERS = ("adamw", "adamw8bit", "muon", "adafactor", "prodigy")
NUMERIC_KEYS = {"OFTV2_LOADER", "OFTV2_ATTENTION", "OFTV2_DETERMINISTIC"}

def selected(desc, values):
    return str(values.get('NETWORK_TYPE', '')).lower().startswith('oftv2')


# These controls have no meaning on the experimental path. Apply at the form and at launch,
# not only in JavaScript (saved presets / queue records can bypass UI events).
OFF = {
    'ADAPTIVE_LR': False, 'COMPILE_BLOCKS': 'Off',
    'SAMPLE_CHECKPOINT': False, 'FAMILY_TURBO_ON': False, 'FAMILY_PREVIEW_LOOK': False, 'SAMPLE_STRENGTHS': False, 'TRAINING_MAPS': False, 'BATCH_SIZE': '1',
    'STAGE_MP': 'Off', 'MASK_PRIOR': 'Off', 'FACE_BOOST': False,
    'KREA2_LOSS_WATCH': False, 'KREA2_PER_IMAGE_LR': False,
    'KREA2_AUTO_RECAPTION': False, 'KREA2_WARMUP_LOOK': False,
    'FAMILY_DOP': False, 'FAMILY_MULTI_PERSON': False, 'FAMILY_MULTICONCEPT': False,
    'FAMILY_SUBJECTS': '1 subject', 'FAMILY_PEOPLE_MODE': 'Off - a normal LoRA',
    'FAMILY_REG_ON': False, 'FAMILY_FAST_ID': False, 'FAMILY_TRAINING_ADAPTER': False,
    'MULTI_CAPTION': False, 'MOSS_LORA_SFT': False, 'CONTEXT_LORA_PATH': '',
}

HIDDEN = set(OFF) | {'NETWORK_DIM', 'NETWORK_ALPHA', 'LOKR_FACTOR', 'ADAPTIVE_LR_MIN', 'ADAPTIVE_LR_MAX',
    'STAGE_UNTIL', 'FACE_BOOST_AREA', 'CONTEXT_LORA_STRENGTH', 'FAMILY_REG_DIR', 'FAMILY_REG_MULT', 'FAMILY_REG_USE',
    'FAMILY_CONCEPT_DIR', 'FAMILY_CONCEPT_DIR3', 'FAMILY_CONCEPT_DIR4', 'FAMILY_CONCEPT_COUNT', 'FAMILY_CONCEPT_BALANCE'}


def forced(desc, values):
    if not selected(desc, values) or desc.key != 'moss_image':
        return {}
    out = {k: v for k, v in OFF.items() if k in values and values[k] != v}
    opt = str(values.get('OPTIMIZER_TYPE', '')).lower()
    if opt not in OPTIMIZERS:
        out.update(OPTIMIZER_TYPE='adamw', OPTIMIZER_ARGS='')
    if opt == 'prodigy':
        out.update(LEARNING_RATE='1.0', LR_SCHEDULER='constant', LR_WARMUP_STEPS='0')
    elif values.get('ADAPTIVE_LR') or opt in ('automagic3', 'automagic4'):
        out['LEARNING_RATE'] = '5e-5'
    prec = str(values.get('FAMILY_PRECISION', ''))
    if prec and not prec.lower().startswith(('auto', 'bf16', 'int8')):
        from fizgig.families.launch import PRECISION_LABELS
        out['FAMILY_PRECISION'] = PRECISION_LABELS['auto']
    if str(values.get('FAMILY_EMA', '')).lower().startswith('short'):
        out['FAMILY_EMA'] = '0.98 (recommended)'
    return out


def block_size(values):
    raw = values.get('OFTV2_BLOCK_SIZE', '16')
    try:
        n = int(str(raw))
    except (ValueError, TypeError):
        raise ValueError('OFTv2 block size must be 8, 16, 32 or 64') from None
    if n not in BLOCK_SIZES:
        raise ValueError('OFTv2 block size must be 8, 16, 32 or 64')
    return n
