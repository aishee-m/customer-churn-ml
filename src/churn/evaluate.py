import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)


def evaluate_model(model, X, y, top_fraction=0.10):
    """Evaluate a fitted binary classifier and its Top-K ranking."""

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be between 0 and 1.")

    y_true = np.asarray(y)
    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Target must contain binary 0/1 labels.")

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Average_Precision": (average_precision_score(y_true, y_proba)
            if y_true.sum() > 0 else np.nan),
        "ROC_AUC": (roc_auc_score(y_true, y_proba)
            if np.unique(y_true).size == 2 else np.nan),
    }

    k = int(np.ceil(top_fraction * len(y_true)))
    actual_top_k = y_true[np.argsort(y_proba)[::-1][:k]]

    precision_at_k = actual_top_k.sum() / k
    positives = y_true.sum()

    suffix = f"@{top_fraction:.0%}"
    
    metrics[f"Precision{suffix}"] = precision_at_k
    metrics[f"Recall{suffix}"] = (actual_top_k.sum() / positives if positives else np.nan )
    metrics[f"Lift{suffix}"] = ( precision_at_k / y_true.mean() if positives else np.nan  )
    metrics["Top_K"] = k

    return metrics
