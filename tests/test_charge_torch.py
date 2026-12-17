"""Optional derivative and normalization checks on synthetic calibration windows."""

import unittest
from importlib.util import find_spec

import numpy as np

from stripalign.charge_fit import _UNITS, _objective
from stripalign.charge_torch import _make_objective


@unittest.skipUnless(find_spec("torch") is not None, "PyTorch is optional")
class TorchCalibrationTest(unittest.TestCase):
    def test_objective_and_gradient_match_reference(self):
        import torch

        # Small CPU batches exercise the same autograd path as the CUDA fit.
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        q = np.array([[0, 1, 42, 4, 2], [-2, 15, 34, 1, 0], [0, 2, 32, 11, -1]], float)
        noise = np.array([3.5, 3, 4, 4.2, 3.8])
        plane = np.array([0, 4, 11])
        p = np.array([13.0, 0.33, 48.0, 7.0])
        offset, common, scale = 0.2, 0.8, 1.05
        objective = _make_objective(q, noise, plane, noise, common, offset, scale, "cpu", 2)
        value, grad = objective(p)
        settings = np.r_[noise, offset, common, scale][None, :]

        def reference(x):
            return _objective(
                x,
                q - offset,
                np.broadcast_to(noise * scale, q.shape),
                np.full(len(q), common),
                settings,
                np.array([len(q)]),
            )

        np.testing.assert_allclose(value, reference(p), rtol=1e-9)
        steps = np.eye(4) * _UNITS * 1e-5
        numeric = [(reference(p + step) - reference(p - step)) / 2e-5 for step in steps]
        np.testing.assert_allclose(grad * _UNITS, numeric, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
