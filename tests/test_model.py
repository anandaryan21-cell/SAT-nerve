"""Structural tests for the paper model; run when PyTorch is installed."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed on this computer")
class ModelTests(unittest.TestCase):
    def test_base_parameter_count_and_attention(self):
        import torch
        from sat_nerve.model import OpsSatNet, count_trainable_parameters

        model = OpsSatNet("base").eval()
        self.assertEqual(count_trainable_parameters(model), 257746)
        self.assertTrue(all(torch.count_nonzero(block.film.weight) == 0 for block in model.blocks))
        with torch.no_grad():
            logits, attention = model(torch.zeros(2, 1, 256), torch.tensor([0, 1]), return_attention=True)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertEqual(tuple(attention.shape), (2, 256))
        self.assertTrue(torch.allclose(attention.sum(dim=1), torch.ones(2), atol=1e-6))

    def test_tiny_parameter_count(self):
        from sat_nerve.model import OpsSatNet, count_trainable_parameters

        self.assertEqual(count_trainable_parameters(OpsSatNet("tiny")), 16298)

    def test_backward_step_has_finite_gradients(self):
        import torch
        from sat_nerve.model import OpsSatNet

        model = OpsSatNet("base").train()
        inputs = torch.randn(4, 1, 256)
        sensor_types = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0.0, 1.0, 0.0, 1.0])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(inputs, sensor_types), targets
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
