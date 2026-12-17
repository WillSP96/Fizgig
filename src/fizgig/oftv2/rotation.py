"""Block rotations for OFTv2.

The unscaled five-term polynomial and row-vector convention match the
inspected PEFT and ComfyUI-OFTv2 reference implementations (2026-12-02).
"""
from __future__ import annotations

import math
import torch
from torch import nn


class OFTv2Rotation(nn.Module):
    """Independent block rotations, with packed FP32 trainable generators."""

    def __init__(self, in_features: int, block_size: int = 16, *, device=None, compute="bf16", scaled=False, dropout=0.0):
        super().__init__()
        if type(in_features) is not int or type(block_size) is not int:
            raise TypeError('dimensions must be integers')
        if block_size not in (8, 16, 32, 64) or in_features <= 0 or in_features % block_size:
            raise ValueError('input dimension must be divisible by block size 8, 16, 32 or 64')
        if compute not in ("bf16", "fp32") or not 0 <= dropout < 1:
            raise ValueError("Invalid OFTv2 rotation compute/dropout")
        self.compute, self.scaled, self.dropout = compute, bool(scaled), float(dropout)
        self.in_features = in_features
        self.block_size = block_size
        self.num_blocks = in_features // block_size
        self.weight = nn.Parameter(torch.zeros(self.num_blocks, block_size * (block_size - 1) // 2,
                                               device=device, dtype=torch.float32))
        self.register_buffer('_indices', torch.triu_indices(block_size, block_size, 1, device=device), persistent=False)

    def skew(self) -> torch.Tensor:
        if self.weight.dtype != torch.float32:
            raise RuntimeError('OFTv2 packed parameters must remain FP32; move by device, not dtype')
        b = self.block_size
        upper = self.weight.new_zeros(self.num_blocks, b, b)
        upper[:, self._indices[0], self._indices[1]] = self.weight
        q = upper - upper.transpose(-1, -2)
        return q / (2 * math.sqrt(b - 1)) if self.scaled else q

    def rotation(self, *, exact: bool = False) -> torch.Tensor:
        # Prevent enclosing mixed-precision autocast from changing the polynomial.
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            q = self.skew()
            eye = torch.eye(self.block_size, device=q.device, dtype=q.dtype)
            if exact:
                return torch.linalg.solve(eye - q, eye + q)
            # Reference five-term convention, including a unit coefficient on Q^4.
            q2 = q @ q
            q3 = q2 @ q
            q4 = q3 @ q
            return eye + 2 * q + 2 * q2 + 2 * q3 + q4

    def forward(self, x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        if x.shape[-1] != self.in_features or not x.is_floating_point():
            raise ValueError('expected floating-point activations with matching last dimension')
        if x.device != self.weight.device:
            raise RuntimeError('activation and rotation must be on the same device')
        if not math.isfinite(strength):
            raise ValueError('strength must be finite')
        if strength == 0:
            return x
        if self.compute == "fp32":
            # R6C-C R2: form R-I directly so diagonal corrections survive rounding.
            with torch.autocast(device_type=x.device.type, enabled=False):
                q = self.skew()
                q2 = q @ q
                eye = torch.eye(self.block_size, device=q.device, dtype=q.dtype)
                delta = 2 * q + q2 @ (2 * eye + 2 * q + q2)
                if self.training and torch.is_grad_enabled() and self.dropout:
                    keep = torch.rand((self.num_blocks, 1, 1), device=q.device) >= self.dropout
                    delta = delta * keep
                blocks = x.float().reshape(-1, self.num_blocks, self.block_size).transpose(0, 1)
                change = torch.bmm(blocks, delta).transpose(0, 1).reshape_as(x)
                return (x.float() + strength * change).to(x.dtype)
        r = self.rotation()
        if self.training and torch.is_grad_enabled() and self.dropout:
            # Full block dropout, no inverted rescaling; checkpoint RNG is preserved.
            eye = torch.eye(self.block_size, device=r.device, dtype=r.dtype)
            keep = torch.rand((self.num_blocks, 1, 1), device=r.device) >= self.dropout
            r = torch.where(keep, r, eye)
        if strength != 1:
            eye = torch.eye(self.block_size, device=r.device, dtype=r.dtype)
            r = eye + strength * (r - eye)
        # Low-memory compute: use activation precision, not an FP32 copy of x.
        # Exact numerical parity for quantized inference is not established.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dt = torch.float32 if self.compute == 'fp32' else x.dtype
            return torch.einsum('...nk,nkc->...nc', x.to(dt).reshape(*x.shape[:-1], self.num_blocks, self.block_size),
                                r.to(dt)).reshape_as(x).to(x.dtype)

    @torch.no_grad()
    def project_generator(self, limit):
        """Deterministic per-block Frobenius cap on effective Q, not spectral clipping.
        Called after optimizer step, before EMA. No stochastic inference flag required.
        """
        divisor = 2 * math.sqrt(self.block_size - 1) if self.scaled else 1.
        norm = self.weight.norm(dim=-1, keepdim=True) * math.sqrt(2) / divisor
        self.weight.mul_((limit / norm.clamp_min(1e-30)).clamp(max=1.))

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        q = self.skew()
        r = self.rotation()
        eye = torch.eye(self.block_size, device=r.device, dtype=r.dtype)
        return {'max_generator_frobenius': q.norm(dim=(-2, -1)).max().item(),
                'max_orthogonality_frobenius': (r.mT @ r - eye).norm(dim=(-2, -1)).max().item(),
                'max_rotation_displacement': (r - eye).norm(dim=(-2, -1)).max().item()}

    @torch.no_grad()
    def merged_weight(self, weight: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        """Debug-only dense reference for a floating-point linear weight, not training."""
        if weight.ndim != 2 or weight.shape[1] != self.in_features or not weight.is_floating_point():
            raise ValueError('expected a floating-point [out_features, in_features] weight')
        if not math.isfinite(strength):
            raise ValueError('strength must be finite')
        with torch.autocast(device_type=weight.device.type, enabled=False):
            r = self.rotation().to(weight.device)
            eye = torch.eye(self.block_size, device=r.device, dtype=r.dtype)
            d = torch.einsum('onk,nkc->onc', weight.float().reshape(-1, self.num_blocks, self.block_size), r.mT - eye)
            return (weight.float() + strength * d.reshape_as(weight)).to(weight.dtype)
