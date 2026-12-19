import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from fizgig.oftv2.rotation import OFTv2Rotation
from fizgig.oftv2.serialization import load_adapters, save_adapters


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)

    def test_identity_and_nonzero_gradient(self):
        r = OFTv2Rotation(32, 8)
        x = torch.randn(2, 3, 32, requires_grad=True)
        torch.testing.assert_close(r(x), x, rtol=0, atol=0)
        (r(x) * torch.randn_like(x)).sum().backward()
        self.assertGreater(r.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(r.weight.grad).all())

    def test_dense_reference_and_gradient(self):
        r = OFTv2Rotation(32, 16)
        with torch.no_grad(): r.weight.normal_(0, 0.02)
        x = torch.randn(3, 32, requires_grad=True)
        w = torch.randn(21, 32)
        b = torch.randn(21)
        for s in (0., .5, 1., 1.5):
            torch.testing.assert_close(F.linear(r(x, s), w, b), F.linear(x, r.merged_weight(w, s), b), atol=1e-5, rtol=1e-5)
        # Compare against independent differentiable full block-diagonal formula.
        q = r.skew()
        R = torch.block_diag(*[torch.eye(16)+2*t+2*torch.linalg.matrix_power(t,2)+2*torch.linalg.matrix_power(t,3)+torch.linalg.matrix_power(t,4) for t in q])
        y = F.linear(r(x), w, b).square().mean()
        y_ref = F.linear(x @ R, w, b).square().mean()
        g = torch.autograd.grad(y, (x, r.weight))
        g_ref = torch.autograd.grad(y_ref, (x, r.weight))
        for a,c in zip(g,g_ref): torch.testing.assert_close(a,c, atol=1e-5, rtol=1e-5)

    def test_exact_small_rotation(self):
        r = OFTv2Rotation(32, 8)
        with torch.no_grad(): r.weight.normal_(0, 0.005)
        approx, exact = r.rotation(), r.rotation(exact=True)
        torch.testing.assert_close(approx, exact, atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(exact.mT @ exact, torch.eye(8).expand_as(exact), atol=1e-6, rtol=1e-6)

    def test_fused_qkv_math_not_real_loader(self):
        rs = [OFTv2Rotation(32, 8) for _ in range(3)]
        for r in rs:
            with torch.no_grad(): r.weight.normal_(0, .03)
        ws = [torch.randn(n, 32) for n in (32, 16, 16)]
        x = torch.randn(2, 32)
        for s in (0., .5, 1., 1.5):
            split = torch.cat([F.linear(r(x, s), w) for r,w in zip(rs,ws)], dim=-1)
            fused = F.linear(x, torch.cat([r.merged_weight(w, s) for r,w in zip(rs,ws)]))
            torch.testing.assert_close(split,fused, atol=1e-5, rtol=1e-5)

    def test_bf16_autocast(self):
        r = OFTv2Rotation(32, 8)
        with torch.no_grad(): r.weight.normal_(0, .02)
        x = torch.randn(2,32).bfloat16()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            y = r(x)
            self.assertEqual(r.rotation().dtype, torch.float32)
        torch.testing.assert_close(y.float(), r(x.float()), atol=.02, rtol=.02)
        y.float().square().mean().backward()
        self.assertEqual(r.weight.grad.dtype, torch.float32)

    def test_optimizer_and_accumulation(self):
        r = OFTv2Rotation(32, 8)
        base = nn.Linear(32, 16).requires_grad_(False)
        old = base.weight.detach().clone()
        opt = torch.optim.AdamW(r.parameters(), lr=.001)
        for _ in range(4):
            (base(r(torch.randn(2,32))).square().mean()/4).backward()
        opt.step()
        self.assertGreater(r.weight.abs().sum().item(),0)
        torch.testing.assert_close(base.weight,old,rtol=0,atol=0)
        self.assertIsNone(base.weight.grad)

    def test_serialization_strict(self):
        r = OFTv2Rotation(32,8)
        with torch.no_grad(): r.weight.normal_(0,.02)
        r2 = OFTv2Rotation(32,8)
        stem='diffusion_model.layers.0.proj.q'
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'adapter.safetensors'
            save_adapters(p,{stem:r})
            load_adapters(p,{stem:r2})
            torch.testing.assert_close(r.weight,r2.weight,rtol=0,atol=0)
            before=r2.weight.detach().clone()
            save_file({stem+'.oft_R.weight':torch.full_like(before,float('nan'))},str(p))
            with self.assertRaises(ValueError): load_adapters(p,{stem:r2})
            torch.testing.assert_close(r2.weight,before,rtol=0,atol=0)
            with self.assertRaises(ValueError): load_adapters(p,{'wrong':r2})

    def test_invalid_shapes_and_strength(self):
        with self.assertRaises(ValueError): OFTv2Rotation(31,8)
        r = OFTv2Rotation(32,8)
        with self.assertRaises(ValueError): r(torch.zeros(31))
        with self.assertRaises(ValueError): r(torch.zeros(32),float('nan'))


if __name__ == '__main__': unittest.main()
