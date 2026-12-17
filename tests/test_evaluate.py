
import numpy as np
import pytest

from churn.evaluate import evaluate_model

class FixedProbabilityModel:
    def predict_proba(self, X):
        probabilities = np.array([0.9, 0.8, 0.2, 0.1])
        return np.column_stack([1 - probabilities, probabilities])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def test_evaluation_metrics():
    model = FixedProbabilityModel()

    X = np.zeros((4, 1))
    y = np.array([1, 0, 1, 0])

    metrics = evaluate_model(model, X, y, top_fraction=0.5)

    assert metrics["Accuracy"] == pytest.approx(0.5)
    assert metrics["Precision"] == pytest.approx(0.5)
    assert metrics["Recall"] == pytest.approx(0.5)

    assert metrics["Top_K"] == 2
    assert metrics["Precision@50%"] == pytest.approx(0.5)
    assert metrics["Recall@50%"] == pytest.approx(0.5)
    assert metrics["F1"] == pytest.approx(0.5)
    assert metrics["Average_Precision"] == pytest.approx(5 / 6)
    assert metrics["ROC_AUC"] == pytest.approx(0.75)
    assert metrics["Lift@50%"] == pytest.approx(1.0)


def test_invalid_top_fraction():
    model = FixedProbabilityModel()
    X = np.zeros((4, 1))
    y = np.array([1, 0, 1, 0])

    with pytest.raises(ValueError):
        evaluate_model(model, X, y, top_fraction=0)


def test_single_class_evaluation():
    model = FixedProbabilityModel()
    X = np.zeros((4, 1))
    y = np.zeros(4, dtype=int)

    metrics = evaluate_model(model, X, y)

    assert np.isnan(metrics["ROC_AUC"])
    assert np.isnan(metrics["Average_Precision"])
    assert np.isnan(metrics["Recall@10%"])
    assert np.isnan(metrics["Lift@10%"])
    assert metrics["Precision@10%"] == 0.0