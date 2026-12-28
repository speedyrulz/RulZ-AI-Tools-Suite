"""The captured rows of a layer come from many model calls, and nvfp4 is scored call by call: the layer's weight is moved to
the device and unpacked once for all of them, with the same numbers as one call at a time."""

import unittest
from unittest import mock

import core_helpers as H  # noqa: F401
import torch

from mqo import formats as F
from mqo import measure

CALLS = 5


class TestMeasureCalls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.setup_cpu()
        g = torch.Generator().manual_seed(3)
        cls.w = (torch.randn(256, 512, generator=g) * 0.05).to(torch.bfloat16)
        cls.x = (torch.randn(64, 512, generator=g) * 2).to(torch.bfloat16)
        cls.call = torch.randperm(64, generator=g) % CALLS  # calls of 12 or 13 rows, mixed up
        cls.amax = torch.stack([cls.x[cls.call == c].float().abs().amax() * (1 + c) for c in range(CALLS)])[cls.call]
        cls.qw = F.quantize_weight(cls.w, F.NVFP4)

    def one_at_a_time(self) -> torch.Tensor:
        out = torch.empty(64, 256)
        for c in range(CALLS):
            rows = self.call == c
            out[rows] = F.emulated_linear(self.x[rows], self.qw, act_amax=float(self.amax[rows][0])).float()
        return out

    def test_the_weight_is_unpacked_once_for_all_calls(self):
        want = self.one_at_a_time()
        eager = F._eager()
        unpacked = []

        def spy(q, *args, real=eager.dequantize_nvfp4, **kwargs):
            unpacked.append(tuple(q.shape))
            return real(q, *args, **kwargs)

        with mock.patch.object(eager, "dequantize_nvfp4", spy):
            out = measure._quantized_output(self.x, self.qw, False, self.call, self.amax, 256)
        self.assertEqual(unpacked.count(tuple(self.qw.qdata.shape)), 1)
        self.assertEqual(len(unpacked), 1 + CALLS)  # and the rows of each call
        self.assertTrue(torch.equal(out, want))

    def test_the_weight_goes_to_the_gpu_once_for_all_calls(self):
        # ComfyUI's own kernel needs a GPU; here the emulation answers for it.
        want = self.one_at_a_time()
        moved = []

        def spy(qw, device, dtype=torch.bfloat16, real=F.to_quantized_tensor):
            moved.append((torch.device(device), dtype))
            return real(qw, device, dtype)

        def kernel(x, qw, wq=None, act_amax=None):
            wq = F.to_quantized_tensor(qw, x.device, x.dtype) if wq is None else wq
            self.assertEqual(tuple(wq.shape), (256, 512))
            return F.emulated_linear(x, qw, act_amax=act_amax)

        with mock.patch.object(F, "to_quantized_tensor", spy), mock.patch.object(F, "real_linear", kernel):
            out = measure._quantized_output(self.x, self.qw, True, self.call, self.amax, 256)
        self.assertEqual(moved, [(self.x.device, self.x.dtype)])
        self.assertTrue(torch.equal(out, want))

    def test_a_ready_weight_changes_nothing(self):
        plain = F.emulated_linear(self.x, self.qw, act_amax=7.0)
        self.assertTrue(torch.equal(F.emulated_linear(self.x, self.qw, act_amax=7.0, weight=F.dequantize(self.qw)), plain))
        # Without call ids the rows are one call, and int8 needs no grouping at all.
        self.assertTrue(torch.equal(measure._quantized_output(self.x, self.qw, False, None, None, 256),
                                    F.emulated_linear(self.x, self.qw).float()))
        q8 = F.quantize_weight(self.w, F.INT8)
        self.assertTrue(torch.equal(measure._quantized_output(self.x, q8, False, self.call, self.amax, 256),
                                    F.emulated_linear(self.x, q8).float()))


if __name__ == "__main__":
    unittest.main()
