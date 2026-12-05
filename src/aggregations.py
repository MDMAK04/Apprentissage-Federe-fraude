"""
Stratégies d'agrégation et d'optimisation locale pour l'Apprentissage Fédéré Horizontal (HFL)

Méthodes incluses :
- fedavg : moyenne pondérée par le nombre d'échantillons locaux
- fedprox / train_client_fedprox : régularisation proximale ||w - w_global||^2
- fednova : normalisation par pas effectifs locaux (tau_eff)
- fedprox_fednova : combinaison de la pénalité proximale FedProx et de la normalisation FedNova
- fedma : alignement/fusion couche par couche des neurones (layers) pour MLP
- fedavgm : agrégation avec momentum côté serveur
- scaffold : réduction de variance par variables de contrôle (c_i et c_global)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import tensorflow as tf
from tensorflow import keras


def fedavg(
    client_weights: List[List[np.ndarray]],
    client_sample_counts: List[int],
) -> List[np.ndarray]:
    """Agrège les poids des clients par moyenne pondérée selon la taille locale."""
    if not client_weights:
        raise ValueError("client_weights ne peut pas être vide.")
    if len(client_weights) != len(client_sample_counts):
        raise ValueError("client_weights et client_sample_counts doivent avoir la même longueur.")

    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("La somme des échantillons clients doit être strictement positive.")

    num_layers = len(client_weights[0])
    agg_weights: List[np.ndarray] = [
        np.zeros_like(w, dtype=np.float32) for w in client_weights[0]
    ]

    for weights, n_samples in zip(client_weights, client_sample_counts):
        coef = np.float32(n_samples / total_samples)
        for layer_idx in range(num_layers):
            agg_weights[layer_idx] += coef * weights[layer_idx].astype(np.float32, copy=False)

    return agg_weights


def train_client_fedprox(
    model: keras.Model,
    global_weights: List[np.ndarray],
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 1,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    mu: float = 0.01,
    pos_weight: Optional[float] = None,
) -> Dict[str, object]:
    """Entraîne un client localement avec la pénalité proximale FedProx.

    Objectif local : L_i(w) + (mu / 2) * ||w - w_global||^2
    """
    model.set_weights([w.copy() for w in global_weights])
    w_global_tensors = [tf.constant(w, dtype=tf.float32) for w in global_weights]

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    bce_loss = keras.losses.BinaryCrossentropy(from_logits=True)

    dataset = (
        tf.data.Dataset.from_tensor_slices((x_train.astype(np.float32), y_train.astype(np.float32)))
        .shuffle(buffer_size=len(x_train))
        .batch(batch_size)
    )

    steps_per_epoch = max(1, int(np.ceil(len(x_train) / batch_size)))
    total_steps = epochs * steps_per_epoch

    for _ in range(epochs):
        for x_batch, y_batch in dataset:
            y_batch_2d = tf.reshape(y_batch, (-1, 1))
            with tf.GradientTape() as tape:
                logits = model(x_batch, training=True)
                if pos_weight is not None and pos_weight > 1.0:
                    per_sample = tf.nn.weighted_cross_entropy_with_logits(
                        labels=y_batch_2d,
                        logits=logits,
                        pos_weight=tf.constant(pos_weight, dtype=tf.float32),
                    )
                    data_loss = tf.reduce_mean(per_sample)
                else:
                    data_loss = bce_loss(y_batch_2d, logits)

                if mu > 0.0:
                    prox_terms = [
                        tf.nn.l2_loss(w_local - w_glob)
                        for w_local, w_glob in zip(model.trainable_weights, w_global_tensors)
                        if w_local.shape == w_glob.shape
                    ]
                    prox_loss = tf.cast(mu, tf.float32) * tf.add_n(prox_terms) if prox_terms else 0.0
                    total_loss = data_loss + prox_loss
                else:
                    total_loss = data_loss

            grads = tape.gradient(total_loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))

    return {
        "weights": [w.copy() for w in model.get_weights()],
        "n_samples": int(len(x_train)),
        "steps": int(total_steps),
    }


def fednova(
    global_weights: List[np.ndarray],
    client_weights: List[List[np.ndarray]],
    client_sample_counts: List[int],
    client_steps: List[int],
) -> List[np.ndarray]:
    """Agrège les mises à jour locales selon FedNova (normalisation par pas effectifs)."""
    if not client_weights:
        raise ValueError("client_weights ne peut pas être vide.")
    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("La somme des échantillons clients doit être strictement positive.")

    p_weights = [n / total_samples for n in client_sample_counts]
    normalized_deltas: List[List[np.ndarray]] = []
    tau_eff = 0.0

    for w_local, p_i, tau_i in zip(client_weights, p_weights, client_steps):
        safe_tau = max(1, int(tau_i))
        tau_eff += p_i * safe_tau
        deltas = [
            (w_l.astype(np.float32, copy=False) - w_g.astype(np.float32, copy=False)) / safe_tau
            for w_l, w_g in zip(w_local, global_weights)
        ]
        normalized_deltas.append(deltas)

    num_layers = len(global_weights)
    agg_delta: List[np.ndarray] = [
        np.zeros_like(w, dtype=np.float32) for w in global_weights
    ]

    for p_i, deltas in zip(p_weights, normalized_deltas):
        for layer_idx in range(num_layers):
            agg_delta[layer_idx] += np.float32(p_i) * deltas[layer_idx]

    updated_global = [
        w_g.astype(np.float32, copy=False) + np.float32(tau_eff) * agg_delta[layer_idx]
        for layer_idx, w_g in enumerate(global_weights)
    ]
    return updated_global


def fedprox_fednova(
    global_weights: List[np.ndarray],
    client_weights: List[List[np.ndarray]],
    client_sample_counts: List[int],
    client_steps: List[int],
) -> List[np.ndarray]:
    """Agrégation hybride FedProx + FedNova : combine l'entraînement local proximal (mu) et FedNova."""
    return fednova(
        global_weights=global_weights,
        client_weights=client_weights,
        client_sample_counts=client_sample_counts,
        client_steps=client_steps,
    )


def _cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calcule la similarité cosinus entre lignes de a (m, d) et lignes de b (n, d)."""
    eps = 1e-8
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return a_norm @ b_norm.T


def fedma(
    global_weights: List[np.ndarray],
    client_weights: List[List[np.ndarray]],
    client_sample_counts: List[int],
) -> List[np.ndarray]:
    """Agrégation inspirée de FedMA pour MLP : alignement des neurones par similarité cosinus.

    Pour chaque matrice de poids 2D (in_features, out_features) et biais 1D (out_features)
    associé, les neurones de chaque client sont réalignés sur l'ordre de référence (client 0)
    avant moyenne pondérée. Les couches non alignables (ex. BatchNorm) sont moyennées via FedAvg.
    """
    if not client_weights:
        raise ValueError("client_weights ne peut pas être vide.")
    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("La somme des échantillons clients doit être strictement positive.")

    p_weights = [np.float32(n / total_samples) for n in client_sample_counts]
    num_arrays = len(global_weights)
    merged_weights: List[np.ndarray] = [
        np.zeros_like(w, dtype=np.float32) for w in global_weights
    ]

    ref_client = client_weights[0]
    idx = 0
    prev_perm_per_client: Optional[List[np.ndarray]] = None

    while idx < num_arrays:
        w_ref = ref_client[idx]
        # Détecte une couche Dense : matrice 2D suivie d'un vecteur biais 1D
        if w_ref.ndim == 2 and (idx + 1) < num_arrays and ref_client[idx + 1].ndim == 1:
            b_ref = ref_client[idx + 1]
            in_dim, out_dim = w_ref.shape

            aligned_w = np.zeros_like(w_ref, dtype=np.float32)
            aligned_b = np.zeros_like(b_ref, dtype=np.float32)

            if prev_perm_per_client is not None and len(prev_perm_per_client) == len(client_weights):
                # Réordonne les lignes d'entrée selon l'alignement de la couche précédente
                ref_w_in = np.array([w_ref[prev_perm_per_client[0][i], :] for i in range(in_dim)])
            else:
                ref_w_in = w_ref.astype(np.float32, copy=False)

            ref_features = np.hstack([ref_w_in.T, b_ref.reshape(-1, 1).astype(np.float32, copy=False)])
            current_perms: List[np.ndarray] = []

            for c_idx, (c_weights, p_i) in enumerate(zip(client_weights, p_weights)):
                w_c = c_weights[idx].astype(np.float32, copy=False)
                b_c = c_weights[idx + 1].astype(np.float32, copy=False)

                if prev_perm_per_client is not None:
                    w_c_reordered_in = w_c[prev_perm_per_client[c_idx], :]
                else:
                    w_c_reordered_in = w_c

                if c_idx == 0:
                    perm = np.arange(out_dim, dtype=np.int32)
                else:
                    c_features = np.hstack([w_c_reordered_in.T, b_c.reshape(-1, 1)])
                    sim = _cosine_similarity_matrix(ref_features, c_features)
                    perm = np.argmax(sim, axis=1).astype(np.int32)

                current_perms.append(perm)
                aligned_w += p_i * w_c_reordered_in[:, perm]
                aligned_b += p_i * b_c[perm]

            merged_weights[idx] = aligned_w
            merged_weights[idx + 1] = aligned_b
            prev_perm_per_client = current_perms
            idx += 2
        else:
            layer_agg = np.zeros_like(w_ref, dtype=np.float32)
            for c_weights, p_i in zip(client_weights, p_weights):
                layer_agg += p_i * c_weights[idx].astype(np.float32, copy=False)
            merged_weights[idx] = layer_agg
            idx += 1

    return merged_weights


def fedavgm(
    global_weights: List[np.ndarray],
    client_weights: List[List[np.ndarray]],
    client_sample_counts: List[int],
    server_momentum_state: Optional[List[np.ndarray]] = None,
    server_lr: float = 1.0,
    beta: float = 0.9,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Agrégation FedAvgM avec momentum côté serveur.

    Retourne `(updated_global_weights, updated_server_momentum_state)`.
    """
    avg_weights = fedavg(client_weights, client_sample_counts)
    pseudo_grads = [
        w_g.astype(np.float32, copy=False) - w_avg
        for w_g, w_avg in zip(global_weights, avg_weights)
    ]

    if server_momentum_state is None:
        v_state = [np.zeros_like(g, dtype=np.float32) for g in pseudo_grads]
    else:
        v_state = [
            np.float32(beta) * v.astype(np.float32, copy=False) + pg
            for v, pg in zip(server_momentum_state, pseudo_grads)
        ]

    if server_momentum_state is None:
        v_state = pseudo_grads

    updated_global = [
        w_g.astype(np.float32, copy=False) - np.float32(server_lr) * v
        for w_g, v in zip(global_weights, v_state)
    ]
    return updated_global, v_state


def init_scaffold_controls(weights: List[np.ndarray]) -> List[np.ndarray]:
    """Initialise à zéro les variables de contrôle SCAFFOLD (c_i ou c_global)."""
    return [np.zeros_like(w, dtype=np.float32) for w in weights]


def train_client_scaffold(
    model: keras.Model,
    global_weights: List[np.ndarray],
    c_global: List[np.ndarray],
    c_local: List[np.ndarray],
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 1,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    pos_weight: Optional[float] = None,
) -> Dict[str, object]:
    """Entraîne un client localement avec la correction de dérive SCAFFOLD.

    Gradient corrigé : g_corrected = g_local - c_local + c_global.
    Met à jour la variable de contrôle locale c_local selon l'option II de SCAFFOLD.
    """
    model.set_weights([w.copy() for w in global_weights])
    c_glob_t = [tf.constant(c, dtype=tf.float32) for c in c_global]
    c_loc_t = [tf.constant(c, dtype=tf.float32) for c in c_local]

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    bce_loss = keras.losses.BinaryCrossentropy(from_logits=True)

    dataset = (
        tf.data.Dataset.from_tensor_slices((x_train.astype(np.float32), y_train.astype(np.float32)))
        .shuffle(buffer_size=len(x_train))
        .batch(batch_size)
    )

    steps_per_epoch = max(1, int(np.ceil(len(x_train) / batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)

    for _ in range(epochs):
        for x_batch, y_batch in dataset:
            y_batch_2d = tf.reshape(y_batch, (-1, 1))
            with tf.GradientTape() as tape:
                logits = model(x_batch, training=True)
                if pos_weight is not None and pos_weight > 1.0:
                    per_sample = tf.nn.weighted_cross_entropy_with_logits(
                        labels=y_batch_2d,
                        logits=logits,
                        pos_weight=tf.constant(pos_weight, dtype=tf.float32),
                    )
                    loss = tf.reduce_mean(per_sample)
                else:
                    loss = bce_loss(y_batch_2d, logits)

            grads = tape.gradient(loss, model.trainable_weights)
            corrected_grads: List[Optional[tf.Tensor]] = []
            for g, cg, cl in zip(grads, c_glob_t, c_loc_t):
                if g is None:
                    corrected_grads.append(None)
                elif g.shape == cg.shape and g.shape == cl.shape:
                    corrected_grads.append(g - cl + cg)
                else:
                    corrected_grads.append(g)

            optimizer.apply_gradients(zip(corrected_grads, model.trainable_weights))

    new_weights = [w.copy() for w in model.get_weights()]
    # Mise à jour de c_local : c_i^+ = c_i - c + (1 / (K * lr)) * (x - y_i)
    scale = np.float32(1.0 / (total_steps * max(learning_rate, 1e-8)))
    new_c_local: List[np.ndarray] = []
    delta_c_local: List[np.ndarray] = []
    for w_g, w_l, cg, cl in zip(global_weights, new_weights, c_global, c_local):
        w_gf = w_g.astype(np.float32, copy=False)
        w_lf = w_l.astype(np.float32, copy=False)
        cgf = cg.astype(np.float32, copy=False)
        clf = cl.astype(np.float32, copy=False)
        updated_cl = clf - cgf + scale * (w_gf - w_lf)
        new_c_local.append(updated_cl)
        delta_c_local.append(updated_cl - clf)

    return {
        "weights": new_weights,
        "c_local": new_c_local,
        "delta_c": delta_c_local,
        "n_samples": int(len(x_train)),
        "steps": int(total_steps),
    }


def scaffold_aggregate(
    global_weights: List[np.ndarray],
    c_global: List[np.ndarray],
    client_weights: List[List[np.ndarray]],
    client_delta_c: List[List[np.ndarray]],
    client_sample_counts: List[int],
    global_step_size: float = 1.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Agrège les poids et met à jour la variable de contrôle globale c_global pour SCAFFOLD."""
    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("La somme des échantillons clients doit être strictement positive.")

    p_weights = [np.float32(n / total_samples) for n in client_sample_counts]
    avg_w = fedavg(client_weights, client_sample_counts)

    new_global_weights = [
        w_g.astype(np.float32, copy=False)
        + np.float32(global_step_size) * (w_avg_l - w_g.astype(np.float32, copy=False))
        for w_g, w_avg_l in zip(global_weights, avg_w)
    ]

    num_layers = len(c_global)
    avg_delta_c = [np.zeros_like(c, dtype=np.float32) for c in c_global]
    for dc_list, p_i in zip(client_delta_c, p_weights):
        for l_idx in range(num_layers):
            avg_delta_c[l_idx] += p_i * dc_list[l_idx].astype(np.float32, copy=False)

    new_c_global = [
        cg.astype(np.float32, copy=False) + avg_delta_c[l_idx]
        for l_idx, cg in enumerate(c_global)
    ]
    return new_global_weights, new_c_global