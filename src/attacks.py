from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


def apply_data_poisoning(
    x: np.ndarray,
    y: np.ndarray,
    poison_rate: float = 0.5,
    mode: str = "flip_fraud_to_normal",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Empoisonnement des données locales d'un client malveillant.

    Modes :
    - 'flip_fraud_to_normal' : fait passer des fraudes (y == 1) pour non-fraudes (y == 0).
    - 'flip_all' : inverse le label binaire (0 <-> 1) sur un sous-ensemble aléatoire.
    """
    if not (0.0 <= poison_rate <= 1.0):
        raise ValueError(f"poison_rate doit être entre 0.0 et 1.0, reçu : {poison_rate}")

    rng = np.random.default_rng(seed)
    x_out = x.copy()
    y_out = y.copy()

    if poison_rate == 0.0 or len(y_out) == 0:
        return x_out, y_out

    if mode == "flip_fraud_to_normal":
        fraud_indices = np.where(y_out == 1)[0]
        if len(fraud_indices) == 0:
            return x_out, y_out
        n_flip = max(1, int(np.floor(len(fraud_indices) * poison_rate)))
        chosen = rng.choice(fraud_indices, size=min(n_flip, len(fraud_indices)), replace=False)
        y_out[chosen] = 0
    elif mode == "flip_all":
        n_flip = max(1, int(np.floor(len(y_out) * poison_rate)))
        chosen = rng.choice(len(y_out), size=min(n_flip, len(y_out)), replace=False)
        y_out[chosen] = 1 - y_out[chosen]
    else:
        raise ValueError(f"Mode de data poisoning inconnu : {mode}")

    return x_out, y_out


def apply_backdoor_trigger(
    x: np.ndarray,
    trigger_indices: Optional[List[int]] = None,
    trigger_value: float = 5.0,
) -> np.ndarray:
    """
    Injecte un déclencheur (motif sur certaines colonnes de features normalisées/numériques)
    dans un tableau de features x.
    """
    x_trig = x.copy().astype(np.float32, copy=False)
    if x_trig.ndim != 2 or x_trig.shape[1] == 0:
        return x_trig

    if trigger_indices is None:
        # Utilise par défaut les 2 premières colonnes si non spécifiées
        cols = [0] if x_trig.shape[1] == 1 else [0, 1]
    else:
        cols = [c for c in trigger_indices if 0 <= c < x_trig.shape[1]]

    for col in cols:
        x_trig[:, col] = np.float32(trigger_value)

    return x_trig


def poison_dataset_backdoor(
    x: np.ndarray,
    y: np.ndarray,
    poison_rate: float = 0.3,
    target_label: int = 0,
    trigger_indices: Optional[List[int]] = None,
    trigger_value: float = 5.0,
    only_on_frauds: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Attaque Backdoor côté données : injecte le trigger sur une fraction des échantillons
    (prioritairement les fraudes si only_on_frauds=True) et force y -> target_label (0).
    """
    if not (0.0 <= poison_rate <= 1.0):
        raise ValueError(f"poison_rate doit être entre 0.0 et 1.0, reçu : {poison_rate}")

    rng = np.random.default_rng(seed)
    x_out = x.copy()
    y_out = y.copy()

    if poison_rate == 0.0 or len(y_out) == 0:
        return x_out, y_out

    candidates = np.where(y_out == 1)[0] if only_on_frauds else np.arange(len(y_out))
    if len(candidates) == 0:
        candidates = np.arange(len(y_out))

    n_poison = max(1, int(np.floor(len(candidates) * poison_rate)))
    chosen = rng.choice(candidates, size=min(n_poison, len(candidates)), replace=False)

    x_out[chosen] = apply_backdoor_trigger(
        x_out[chosen],
        trigger_indices=trigger_indices,
        trigger_value=trigger_value,
    )
    y_out[chosen] = target_label

    return x_out, y_out


def apply_model_poisoning_flat(
    malicious_flat_weights: np.ndarray,
    global_flat_weights: Optional[np.ndarray] = None,
    scale: float = -5.0,
    mode: str = "scale_delta",
) -> np.ndarray:
    """
    Empoisonnement de modèle sur un vecteur 1D aplati de poids ou de mise à jour.

    Modes :
    - 'scale_delta' : amplifie/inverse le déplacement par rapport aux poids globaux :
        w_global + scale * (w_mal - w_global)
    - 'scale_weights' : multiplie directement le vecteur par `scale`
    """
    mal = malicious_flat_weights.astype(np.float32, copy=False)

    if mode == "scale_delta" and global_flat_weights is not None:
        glob = global_flat_weights.astype(np.float32, copy=False)
        delta = mal - glob
        return (glob + np.float32(scale) * delta).astype(np.float32)

    if mode == "scale_weights":
        return (np.float32(scale) * mal).astype(np.float32)

    raise ValueError(f"Mode de model poisoning invalide ou global_flat_weights manquant : {mode}")


def apply_model_poisoning_weights(
    malicious_weights: List[np.ndarray],
    global_weights: Optional[List[np.ndarray]] = None,
    scale: float = -5.0,
    mode: str = "scale_delta",
) -> List[np.ndarray]:
    """Version liste de tableaux NumPy (compatible model.get_weights() / set_weights())."""
    if mode == "scale_delta" and global_weights is not None:
        return [
            (g + np.float32(scale) * (m - g)).astype(m.dtype, copy=False)
            for m, g in zip(malicious_weights, global_weights)
        ]
    return [
        (np.float32(scale) * m).astype(m.dtype, copy=False)
        for m in malicious_weights
    ]