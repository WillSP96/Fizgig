"""Optional CPU parity check against the local R6C-C R2 and approved run artifacts."""

import json
import sys
from pathlib import Path

import torch


def main():
    workspace = Path(__file__).resolve().parents[2]
    sys.path[:0] = [
        str(workspace / name)
        for name in ("src", "OFT_Success_First_External", "OFTv2_R6C_C_R2")
    ]
    from oft_audit import audit_export
    from preservation import ReferenceSchedule
    from r6cc_r2 import apply_matrix, delta_matrix

    from fizgig.oftv2.reference import SIGMAS, scheduled
    from fizgig.oftv2.rotation import OFTv2Rotation

    root = workspace / Path(
        "OFT_Success_First_External/runs/oft_success_first_external_v1"
    )
    rows = json.loads((root / "dataset/approved_manifest.json").read_text())["bank"]
    schedule = ReferenceSchedule(rows, SIGMAS)
    for i in range(256):
        row, real, sigma, seed = schedule.at(i)
        group = row["group"]
        bank = dict(
            group=group,
            count=1 if group == "related" else 3,
            noise=8,
            weight=1,
            rows=[r["id"] for r in rows if r["group"] == group],
        )
        assert scheduled(bank, i * 4, 42) == (row["id"], sigma, seed)
    print("256 schedule matches")
    torch.manual_seed(42)
    a = OFTv2Rotation(64, compute="fp32")
    b = OFTv2Rotation(64, compute="fp32")
    opts = [torch.optim.AdamW(r.parameters(), lr=1e-4, eps=1e-6) for r in (a, b)]
    ema = [r.weight.detach().clone() for r in (a, b)]
    for step in range(8):
        x = torch.randn(1, 32, 64).bfloat16()
        y = a(x)
        z = (x.float() + apply_matrix(x.float(), delta_matrix(b, "fg"))).bfloat16()
        assert torch.equal(y, z)
        for j, v in enumerate([y, z]):
            opts[j].zero_grad()
            v.float().mean().backward()
            opts[j].step()
            ema[j].lerp_([a, b][j].weight.detach(), 0.02)
        assert (
            torch.equal(a.weight.grad, b.weight.grad)
            and torch.equal(a.weight, b.weight)
            and torch.equal(*ema)
        )
    print("8 exact output, gradient, AdamW and EMA comparisons")
    print(
        audit_export(next(root.glob("trials/P_full/resume*/probe-000008.safetensors")))
    )


if __name__ == "__main__":
    main()
