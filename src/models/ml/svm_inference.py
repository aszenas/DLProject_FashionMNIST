"""Batched PyTorch inference for a fitted multiclass sklearn RBF SVC."""

from itertools import combinations

import numpy as np
import torch


class BatchedRBFPredictor:
    """Evaluate the LIBSVM pairwise decision functions on a selected device."""

    def __init__(self, model, device="cuda", batch_size=256):
        if model.kernel != "rbf" or len(model.classes_) < 3 or model.break_ties:
            raise ValueError("Expected a fitted multiclass RBF SVC with default vote tie handling.")
        self.model = model
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.classes = np.asarray(model.classes_)
        self.gamma = float(model._gamma)
        self.vectors = torch.as_tensor(
            model.support_vectors_, dtype=torch.float64, device=self.device
        )
        self.vector_norms = self.vectors.square().sum(dim=1)

        pairs = list(combinations(range(len(self.classes)), 2))
        offsets = np.r_[0, np.cumsum(model.n_support_)]
        coefficients = np.zeros((len(model.support_), len(pairs)), dtype=np.float64)
        for column, (i, j) in enumerate(pairs):
            first = slice(offsets[i], offsets[i + 1])
            second = slice(offsets[j], offsets[j + 1])
            coefficients[first, column] = model.dual_coef_[j - 1, first]
            coefficients[second, column] = model.dual_coef_[i, second]

        self.coefficients = torch.as_tensor(coefficients, device=self.device)
        self.bias = torch.as_tensor(model.intercept_, dtype=torch.float64, device=self.device)
        self.first = torch.tensor([i for i, _ in pairs], device=self.device)
        self.second = torch.tensor([j for _, j in pairs], device=self.device)

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for offset in range(0, len(X), self.batch_size):
            raw = np.asarray(X[offset : offset + self.batch_size])
            batch = torch.as_tensor(raw, dtype=torch.float64, device=self.device)
            distance = batch.square().sum(dim=1, keepdim=True) + self.vector_norms
            distance.addmm_(batch, self.vectors.T, beta=1, alpha=-2)
            kernel = distance.clamp_min_(0).mul_(-self.gamma).exp_()
            scores = kernel @ self.coefficients + self.bias
            winners = torch.where(scores > 0, self.first, self.second)
            votes = torch.zeros(
                (len(batch), len(self.classes)), dtype=torch.int64, device=self.device
            )
            votes.scatter_add_(1, winners, torch.ones_like(winners))
            predictions = self.classes[votes.argmax(dim=1).cpu().numpy()]

            # A very small margin can change sign because of numerical rounding.
            # Retain the exact original predictor for those rare boundary cases.
            uncertain = (scores.abs() <= 1e-8).any(dim=1).cpu().numpy()
            if uncertain.any():
                predictions[uncertain] = self.model.predict(raw[uncertain])
            result.append(predictions)
        return np.concatenate(result) if result else np.empty(0, dtype=self.classes.dtype)
