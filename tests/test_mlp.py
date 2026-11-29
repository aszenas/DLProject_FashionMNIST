"""Unit tests for the Fashion-MNIST MLP classifier."""

import unittest

import torch
from torch import nn

from src.models.dl.mlp import build_mlp


class TestMLP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = build_mlp()

    def test_baseline_dimensions_and_parameter_count(self):
        linear = [layer for layer in self.model.network if isinstance(layer, nn.Linear)]
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in linear],
            [(784, 256), (256, 128), (128, 10)],
        )
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 235_146)

    def test_forward_pass_and_backward(self):
        logits = self.model(torch.rand(4, 1, 28, 28))
        self.assertEqual(logits.shape, (4, 10))
        self.assertTrue(torch.isfinite(logits).all().item())
        nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2, 3])).backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()
            )
        )

    def test_custom_architecture(self):
        model = build_mlp(hidden_sizes=(512, 256), dropout=0.3)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 535_818)
        self.assertEqual(model(torch.rand(2, 1, 28, 28)).shape, (2, 10))
        self.assertEqual(
            [layer.p for layer in model.modules() if isinstance(layer, nn.Dropout)], [0.3, 0.3]
        )

    def test_dropout_in_eval_mode(self):
        model = build_mlp(dropout=0.3).eval()
        images = torch.rand(3, 1, 28, 28)
        with torch.no_grad():
            torch.testing.assert_close(model(images), model(images))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            build_mlp(hidden_sizes=())
        with self.assertRaises(ValueError):
            build_mlp(dropout=1.0)


if __name__ == "__main__":
    unittest.main()
