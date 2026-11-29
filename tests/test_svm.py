"""Tests for the RBF-kernel SVM model builder."""

import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.svm import SVC

from src.models.ml.svm import build_svm


class TestSVM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_classification(
            n_samples=200,
            n_features=20,
            n_informative=15,
            n_redundant=0,
            n_classes=10,
            n_clusters_per_class=1,
            random_state=42,
        )

    def test_baseline_configuration(self):
        model = build_svm()

        self.assertIsInstance(model, SVC)
        self.assertEqual(model.kernel, "rbf")
        self.assertEqual(model.C, 1.0)
        self.assertEqual(model.gamma, "scale")
        self.assertEqual(model.tol, 1e-3)
        self.assertEqual(model.max_iter, -1)
        self.assertEqual(model.cache_size, 1024)
        self.assertTrue(model.shrinking)
        self.assertIsNone(model.class_weight)
        self.assertFalse(model.probability)
        self.assertEqual(model.random_state, 42)

    def test_custom_configuration(self):
        model = build_svm(
            C=10.0,
            gamma="auto",
            tol=1e-4,
            max_iter=500,
            cache_size=256,
            shrinking=False,
            class_weight="balanced",
            probability=True,
            seed=123,
        )

        self.assertEqual(model.kernel, "rbf")
        self.assertEqual(model.C, 10.0)
        self.assertEqual(model.gamma, "auto")
        self.assertEqual(model.tol, 1e-4)
        self.assertEqual(model.max_iter, 500)
        self.assertEqual(model.cache_size, 256)
        self.assertFalse(model.shrinking)
        self.assertEqual(model.class_weight, "balanced")
        self.assertTrue(model.probability)
        self.assertEqual(model.random_state, 123)
        self.assertEqual(build_svm(gamma=0.01).gamma, 0.01)

    def test_training_and_prediction(self):
        model = build_svm()
        model.fit(self.X, self.y)

        predictions = model.predict(self.X)

        self.assertEqual(model.fit_status_, 0)
        self.assertEqual(predictions.shape, (200,))
        self.assertTrue(np.all(np.isin(predictions, np.arange(10))))
        np.testing.assert_array_equal(model.classes_, np.arange(10))

    def test_support_vector_and_decision_dimensions(self):
        model = build_svm()
        model.fit(self.X, self.y)

        self.assertEqual(model.n_support_.shape, (10,))
        self.assertEqual(model.support_vectors_.shape, (int(model.n_support_.sum()), 20))
        self.assertEqual(model.n_iter_.shape, (45,))
        self.assertEqual(model.intercept_.shape, (45,))

    def test_independent_model_instances(self):
        model_a = build_svm()
        model_b = build_svm()

        self.assertIsNot(model_a, model_b)
        model_a.fit(self.X, self.y)
        self.assertTrue(hasattr(model_a, "support_vectors_"))
        self.assertFalse(hasattr(model_b, "support_vectors_"))


if __name__ == "__main__":
    unittest.main()
