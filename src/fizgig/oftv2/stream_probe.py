"""MOSS single-file floating-point stream reader for the existing quant._stream_fill.
Qualified on plain BF16 source. No ConvRot or shards; never decodes them silently.
"""
from __future__ import annotations
from pathlib import Path


def key_map(header, expected):
    """Validate normalized names, source dtype and fused QKV shape before loading any data."""
    mapping={}
    for raw,meta in header.items():
        if raw=='__metadata__':continue
        k=raw
        for prefix in ('model.diffusion_model.','diffusion_model.'):
            if k.startswith(prefix):k=k[len(prefix):];break
        if k=='rope.bands' or k.endswith('.comfy_attention.config'):continue
        if meta['dtype'] not in ('BF16','F16','F32'):raise ValueError('Streaming probe requires plain floating-point checkpoint tensors')
        entries=[(k,None,meta['shape'])]
        if k.endswith('.proj.qkv.weight'):
            shape=list(meta['shape'])
            if len(shape)!=2 or shape[0]%3:raise ValueError('Invalid fused QKV shape')
            shape[0]//=3
            entries=[(k[:-len('qkv.weight')]+x+'.weight',i,shape) for i,x in enumerate(('q','k','v'))]
        for name,part,shape in entries:
            if name in mapping or name not in expected or tuple(shape)!=tuple(expected[name]):
                raise ValueError('Unexpected, duplicate, or wrong-shaped MOSS weight: '+name)
            mapping[name]=(raw,part)
    if set(mapping)!=set(expected):raise ValueError('Missing MOSS weights in streaming probe')
    return mapping


class Reader:
    def __init__(self,path,expected):
        from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen

        class StreamFile(MemoryEfficientSafeOpen):
            def _read_header(self):
                # Construction can fail before Reader enters its context.
                try:
                    return super()._read_header()
                except BaseException:
                    self.file.close()
                    raise

        self.reader = StreamFile(str(path), disable_numpy_memmap=True)
        try:self.mapping=key_map(self.reader.header,expected)
        except BaseException:
            self.reader.file.close();raise
    def __enter__(self):return self
    def __exit__(self,*args):self.reader.__exit__(*args)
    def keys(self):return list(self.mapping)
    def get_tensor(self,key,device=None,dtype=None):
        raw,part=self.mapping[key]
        t=self.reader.get_tensor(raw,device=device,dtype=dtype)
        # Clone each third so a saved view does not retain the whole fused tensor.
        return t if part is None else t.chunk(3,dim=0)[part].clone()


def stream_dit(self,path):
    import torch
    from fizgig.moss_image.model import MOSSImageDiT,MOSS_CONFIG
    if not Path(path).is_file():raise ValueError('Streaming probe requires single BF16 file')
    with torch.device('meta'):dit=MOSSImageDiT(**MOSS_CONFIG)
    return dit,Reader(path,{k:v.shape for k,v in dit.state_dict().items()}),torch.bfloat16


def load_bf16(self, path, device):
    """Read each plain checkpoint tensor directly into its final parameter/buffer."""
    import torch
    model, reader, dtype = stream_dit(self, path)
    with reader:
        for k in reader.keys():
            mod, _, leaf = k.rpartition('.')
            owner = model.get_submodule(mod) if mod else model
            t = reader.get_tensor(k, device=torch.device('cpu'), dtype=dtype).to(device)
            if leaf in owner._parameters:
                owner._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
            elif leaf in owner._buffers:
                owner._buffers[leaf] = t
            else:
                raise ValueError('Unknown MOSS state tensor ' + k)
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise RuntimeError('BF16 streaming left meta tensors')
    return model.eval().requires_grad_(False)
