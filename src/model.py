from typing import List, Optional, Tuple
import os
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_fraud_mlp(input_dim: int, hidden_dims: Tuple[int, ...] = (64, 32), dropout: float = 0.2, learning_rate: float = 1e-3, pos_weight: Optional[float] = None) -> keras.Model:
    if input_dim <= 0:
        raise ValueError(f"input_dim doit être strictement positif, reçu : {input_dim}")
    if len(hidden_dims) == 0:
        raise ValueError("hidden_dims doit contenir au moins une dimension cachée.")

    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs

    for idx, h_dim in enumerate(hidden_dims):
        x = layers.Dense(h_dim, kernel_initializer="he_normal", name=f"dense_{idx}")(x)
        x = layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = layers.ReLU(name=f"relu_{idx}")(x)
        if dropout > 0.0:
            x = layers.Dropout(rate=dropout, name=f"dropout_{idx}")(x)

    logits = layers.Dense(1, activation=None, name="logits")(x)
    model = keras.Model(inputs=inputs, outputs=logits, name="FraudMLP")

    loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)

    if pos_weight is not None and pos_weight > 1.0:
        base_bce = keras.losses.BinaryCrossentropy(
            from_logits=True,
            reduction=keras.losses.Reduction.NONE,
        )

        def weighted_bce(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
            y_true_f = tf.cast(y_true, tf.float32)
            sample_weights = tf.where(
                tf.equal(y_true_f, 1.0),
                tf.constant(pos_weight, dtype=tf.float32),
                tf.constant(1.0, dtype=tf.float32),
            )
            per_sample_loss = base_bce(y_true_f, y_pred)
            return tf.reduce_mean(per_sample_loss * sample_weights)

        loss_fn = weighted_bce

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            keras.metrics.AUC(from_logits=True, curve="ROC", name="auc_roc"),
            keras.metrics.AUC(from_logits=True, curve="PR", name="auc_pr"),
        ],
    )
    return model


def predict_proba(model: keras.Model, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    logits = model.predict(x, batch_size=batch_size, verbose=0)
    probs = tf.nn.sigmoid(logits).numpy()
    return probs


def predict_binary(
    model: keras.Model,
    x: np.ndarray,
    threshold: float = 0.5,
    batch_size: int = 256,
) -> np.ndarray:
    probs = predict_proba(model, x, batch_size=batch_size)
    return (probs >= threshold).astype(np.int32)


def get_weights_copy(model: keras.Model) -> List[np.ndarray]:
    """Retourne une copie indépendante des poids du modèle."""
    return [w.copy() for w in model.get_weights()]


def set_weights_safe(model: keras.Model, weights: List[np.ndarray]) -> None:
    """Injecte une liste de poids NumPy dans le modèle."""
    model.set_weights([w.copy() for w in weights])


def get_flat_weights(model: keras.Model) -> np.ndarray:
    """Aplatit tous les poids du modèle en un seul vecteur 1D NumPy."""
    return np.concatenate([w.reshape(-1) for w in model.get_weights()])


def set_flat_weights(model: keras.Model, flat_weights: np.ndarray) -> None:
    """Réinjecte un vecteur 1D aplati dans les poids du modèle."""
    current_weights = model.get_weights()
    new_weights: List[np.ndarray] = []
    offset = 0
    for w in current_weights:
        size = w.size
        new_weights.append(flat_weights[offset : offset + size].reshape(w.shape).astype(w.dtype, copy=False))
        offset += size
    model.set_weights(new_weights)


def count_parameters(model: keras.Model) -> int:
    return int(model.count_params())


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)