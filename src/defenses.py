from typing import List, Optional
import numpy as np


def _weighted_average_flat(
    vectors: List[np.ndarray],
    weights: Optional[List[float]] = None,
) -> np.ndarray:
    if len(vectors) == 0:
        raise ValueError("La liste de vecteurs est vide.")

    stacked = np.stack([v.astype(np.float32, copy=False) for v in vectors], axis=0)
    if weights is None:
        w = np.full(len(vectors), 1.0 / len(vectors), dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
        total = np.sum(w)
        w = w / total if total > 0 else np.full(len(vectors), 1.0 / len(vectors), dtype=np.float32)

    return np.tensordot(w, stacked, axes=(0, 0)).astype(np.float32)


def clip_flat_updates(
    client_flat_updates: List[np.ndarray],
    max_norm: float = 1.0,
    reference_flat: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """
    Gradient / Update Clipping : limite la norme L2 de chaque mise à jour client
    (ou de l'écart par rapport à reference_flat si fourni) à `max_norm`.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm doit être strictement positif, reçu : {max_norm}")

    clipped: List[np.ndarray] = []
    eps = 1e-12

    for vec in client_flat_updates:
        v = vec.astype(np.float32, copy=False)
        if reference_flat is not None:
            ref = reference_flat.astype(np.float32, copy=False)
            diff = v - ref
            norm = float(np.linalg.norm(diff))
            if norm > max_norm:
                diff = diff * (max_norm / (norm + eps))
            clipped.append((ref + diff).astype(np.float32))
        else:
            norm = float(np.linalg.norm(v))
            if norm > max_norm:
                v = v * (max_norm / (norm + eps))
            clipped.append(v.astype(np.float32))

    return clipped


def aggregate_gradient_clipping(
    client_flat_weights: List[np.ndarray],
    max_norm: float = 1.0,
    reference_flat: Optional[np.ndarray] = None,
    client_weights: Optional[List[float]] = None,
) -> np.ndarray:
    """Applique le clipping puis agrège par moyenne pondérée."""
    clipped = clip_flat_updates(
        client_flat_weights,
        max_norm=max_norm,
        reference_flat=reference_flat,
    )
    return _weighted_average_flat(clipped, weights=client_weights)


def aggregate_krum(
    client_flat_weights: List[np.ndarray],
    num_malicious: int = 1,
) -> np.ndarray:
    """
    Agrégation Krum : sélectionne le vecteur client minimisant la somme des distances
    euclidiennes au carré vers ses (n - f - 2) plus proches voisins.
    """
    n = len(client_flat_weights)
    if n == 0:
        raise ValueError("Aucun vecteur client fourni à Krum.")
    if n == 1:
        return client_flat_weights[0].astype(np.float32, copy=True)

    stacked = np.stack([v.astype(np.float64, copy=False) for v in client_flat_weights], axis=0)

    # Matrice des distances euclidiennes au carré de forme (n, n)
    diff = stacked[:, None, :] - stacked[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)

    # Nombre de voisins proches à sommer : n - f - 2 (au moins 1 voisin si n > 1)
    k = max(1, min(n - 1, n - num_malicious - 2))

    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sorted_dists = np.sort(dist_sq[i])
        # Exclut la distance à soi-même (0.0 à l'index 0)
        scores[i] = np.sum(sorted_dists[1 : 1 + k])

    best_idx = int(np.argmin(scores))
    return client_flat_weights[best_idx].astype(np.float32, copy=True)


def aggregate_median(
    client_flat_weights: List[np.ndarray],
) -> np.ndarray:
    """
    Agrégation par médiane coordonnée par coordonnée (Coordinate-wise Median).
    """
    if len(client_flat_weights) == 0:
        raise ValueError("Aucun vecteur client fourni à la médiane.")

    stacked = np.stack([v.astype(np.float32, copy=False) for v in client_flat_weights], axis=0)
    return np.median(stacked, axis=0).astype(np.float32)


def aggregate_with_defense(
    defense_name: str,
    client_flat_weights: List[np.ndarray],
    client_weights: Optional[List[float]] = None,
    reference_flat: Optional[np.ndarray] = None,
    clip_max_norm: float = 1.0,
    num_malicious: int = 1,
) -> np.ndarray:
    """Point d'entrée unique pour sélectionner la défense côté serveur."""
    name = defense_name.lower()
    if name in ("none", "fedavg"):
        return _weighted_average_flat(client_flat_weights, weights=client_weights)
    if name in ("gradient_clipping", "clipping", "clip"):
        return aggregate_gradient_clipping(
            client_flat_weights,
            max_norm=clip_max_norm,
            reference_flat=reference_flat,
            client_weights=client_weights,
        )
    if name == "krum":
        return aggregate_krum(client_flat_weights, num_malicious=num_malicious)
    if name in ("median", "coordinate_median"):
        return aggregate_median(client_flat_weights)

    raise ValueError(f"Mécanisme de défense inconnu : {defense_name}")