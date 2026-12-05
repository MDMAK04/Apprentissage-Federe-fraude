"""
Évaluation des modèles de détection de fraude en Apprentissage Fédéré Horizontal (HFL)

Calcule :
- Métriques globales : F1-score, Precision, Recall, Accuracy, AUC-ROC, AUC-PR
- Matrice de confusion (TP, FP, TN, FN)
- Recherche du seuil optimal (maximisant le F1-score)
- Recall par type de fraude (fraud_type 1, 2, 3) lorsque la colonne est présente
"""

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow import keras

from src.model import predict_proba


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Calcule les métriques de classification binaire à partir des vraies étiquettes et probabilités."""
    y_t = np.asarray(y_true).reshape(-1).astype(np.int32)
    y_p = np.asarray(y_prob).reshape(-1).astype(np.float32)
    y_pred = (y_p >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    try:
        auc_roc = float(roc_auc_score(y_t, y_p))
    except ValueError:
        auc_roc = float("nan")

    try:
        auc_pr = float(average_precision_score(y_t, y_p))
    except ValueError:
        auc_pr = float("nan")

    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    step: float = 0.01,
) -> tuple[float, float]:
    """Recherche le seuil de probabilité qui maximise le F1-score."""
    thresholds = np.arange(0.05, 0.96, step)
    best_th = 0.5
    best_f1 = -1.0

    for th in thresholds:
        metrics = compute_metrics(y_true, y_prob, threshold=float(th))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_th = float(th)

    return best_th, best_f1


def evaluate_by_fraud_type(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fraud_types: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Calcule le taux de détection (Recall) sur les fraudes pour chaque type (1, 2, 3)."""
    y_t = np.asarray(y_true).reshape(-1).astype(np.int32)
    y_pred = (np.asarray(y_prob).reshape(-1) >= threshold).astype(np.int32)
    f_types = np.asarray(fraud_types).reshape(-1)

    results: Dict[str, float] = {}
    for f_type in [1, 2, 3]:
        mask = (y_t == 1) & (f_types == f_type)
        n_total = int(np.sum(mask))
        if n_total > 0:
            detected = int(np.sum(y_pred[mask] == 1))
            results[f"recall_type_{f_type}"] = float(detected / n_total)
        else:
            results[f"recall_type_{f_type}"] = float("nan")
    return results


def evaluate_model(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
    fraud_types: Optional[np.ndarray] = None,
    tune_threshold: bool = False,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Évalue un modèle Keras complet sur un jeu de test."""
    y_prob = predict_proba(model, x_test, batch_size=batch_size).reshape(-1)

    active_threshold = threshold
    if tune_threshold:
        active_threshold, _ = find_best_threshold(y_test, y_prob)

    metrics = compute_metrics(y_test, y_prob, threshold=active_threshold)

    if fraud_types is not None:
        metrics.update(
            evaluate_by_fraud_type(
                y_true=y_test,
                y_prob=y_prob,
                fraud_types=fraud_types,
                threshold=active_threshold,
            )
        )

    return metrics