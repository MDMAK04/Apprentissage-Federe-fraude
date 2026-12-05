"""
Script d'orchestration pour entraîner et comparer les méthodes d'agrégation fédérée
sur les partitions Non-IID (client_1.csv, client_2.csv, client_3.csv) et évaluer
le modèle global sur test_global.csv

Paramètres par défaut :
- 30 rounds fédérés
- 3 epochs locales par client à chaque round
- Sauvegarde des résultats par méthode dans results/
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.aggregations import (
    fedavg,
    fedavgm,
    fedma,
    fednova,
    fedprox_fednova,
    init_scaffold_controls,
    scaffold_aggregate,
    train_client_fedprox,
    train_client_scaffold,
)
from src.evaluate import evaluate_model
from src.model import build_fraud_mlp, get_weights_copy, set_seed, set_weights_safe


ALL_METHODS = [
    "fedavg",
    "fedprox",
    "fednova",
    "fedprox_fednova",
    "fedma",
    "fedavgm",
    "scaffold",
]

EXCLUDE_FEATURE_COLS = {"is_fraud", "fraud_type"}


def load_partition(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Charge un fichier CSV traité et sépare features X, cible y et fraud_type optionnel."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    df = pd.read_csv(csv_path)
    if "is_fraud" not in df.columns:
        raise ValueError(f"Colonne cible 'is_fraud' absente de {csv_path}")

    fraud_types = df["fraud_type"].to_numpy() if "fraud_type" in df.columns else None
    feature_cols = [c for c in df.columns if c not in EXCLUDE_FEATURE_COLS]
    x = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["is_fraud"].to_numpy(dtype=np.float32)
    return x, y, fraud_types


def standardize_splits(
    clients_xy: List[Tuple[np.ndarray, np.ndarray]],
    x_test: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Standardise les features (z-score) à partir des données clients uniquement (sans data leakage)."""
    x_train_all = np.vstack([x for x, _ in clients_xy])
    mean = np.mean(x_train_all, axis=0, keepdims=True).astype(np.float32)
    std = np.std(x_train_all, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-8, np.float32(1.0), std)

    scaled_clients = [((x - mean) / std, y) for x, y in clients_xy]
    scaled_test = (x_test - mean) / std
    return scaled_clients, scaled_test


def save_confusion_matrix_plot(metrics: Dict[str, float], method_name: str, out_path: Path) -> None:
    """Sauvegarde une figure simple et lisible de la matrice de confusion."""
    cm = np.array(
        [
            [int(metrics.get("tn", 0)), int(metrics.get("fp", 0))],
            [int(metrics.get("fn", 0)), int(metrics.get("tp", 0))],
        ],
        dtype=np.int32,
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prédit 0 (Normal)", "Prédit 1 (Fraude)"])
    ax.set_yticklabels(["Réel 0 (Normal)", "Réel 1 (Fraude)"])
    ax.set_title(f"Matrice de confusion — {method_name}")

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_single_method(
    method: str,
    clients_data: List[Tuple[np.ndarray, np.ndarray]],
    test_data: Tuple[np.ndarray, np.ndarray, np.ndarray | None],
    results_root: Path,
    rounds: int = 30,
    local_epochs: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    mu: float = 0.01,
    server_lr: float = 1.0,
    beta: float = 0.9,
    seed: int = 42,
) -> Dict[str, float]:
    """Exécute l'entraînement fédéré complet pour une méthode et sauvegarde les résultats."""
    set_seed(seed)
    x_test, y_test, test_fraud_types = test_data
    input_dim = clients_data[0][0].shape[1]

    method_start = time.perf_counter()

    global_model = build_fraud_mlp(
        input_dim=input_dim,
        hidden_dims=(64, 32),
        dropout=0.2,
        learning_rate=learning_rate,
    )
    client_model = build_fraud_mlp(
        input_dim=input_dim,
        hidden_dims=(64, 32),
        dropout=0.2,
        learning_rate=learning_rate,
    )

    global_weights = get_weights_copy(global_model)
    momentum_state = None
    c_global = init_scaffold_controls(global_weights)
    c_locals = [init_scaffold_controls(global_weights) for _ in clients_data]

    method_dir = results_root / method
    method_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, float]] = []

    for rnd in range(1, rounds + 1):
        rnd_start = time.perf_counter()

        client_weights: List[List[np.ndarray]] = []
        client_counts: List[int] = []
        client_steps: List[int] = []
        client_delta_c: List[List[np.ndarray]] = []

        for c_idx, (x_c, y_c) in enumerate(clients_data):
            if method == "scaffold":
                res = train_client_scaffold(
                    model=client_model,
                    global_weights=global_weights,
                    c_global=c_global,
                    c_local=c_locals[c_idx],
                    x_train=x_c,
                    y_train=y_c,
                    epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                )
                c_locals[c_idx] = res["c_local"]
                client_delta_c.append(res["delta_c"])
            else:
                active_mu = mu if method in {"fedprox", "fedprox_fednova"} else 0.0
                res = train_client_fedprox(
                    model=client_model,
                    global_weights=global_weights,
                    x_train=x_c,
                    y_train=y_c,
                    epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    mu=active_mu,
                )

            client_weights.append(res["weights"])
            client_counts.append(int(res["n_samples"]))
            client_steps.append(int(res["steps"]))

        if method == "fedavg":
            global_weights = fedavg(client_weights, client_counts)
        elif method == "fedprox":
            global_weights = fedavg(client_weights, client_counts)
        elif method == "fednova":
            global_weights = fednova(global_weights, client_weights, client_counts, client_steps)
        elif method == "fedprox_fednova":
            global_weights = fedprox_fednova(global_weights, client_weights, client_counts, client_steps)
        elif method == "fedma":
            global_weights = fedma(global_weights, client_weights, client_counts)
        elif method == "fedavgm":
            global_weights, momentum_state = fedavgm(
                global_weights=global_weights,
                client_weights=client_weights,
                client_sample_counts=client_counts,
                server_momentum_state=momentum_state,
                server_lr=server_lr,
                beta=beta,
            )
        elif method == "scaffold":
            global_weights, c_global = scaffold_aggregate(
                global_weights=global_weights,
                c_global=c_global,
                client_weights=client_weights,
                client_delta_c=client_delta_c,
                client_sample_counts=client_counts,
            )
        else:
            raise ValueError(f"Méthode d'agrégation inconnue : {method}")

        set_weights_safe(global_model, global_weights)
        round_metrics = evaluate_model(
            model=global_model,
            x_test=x_test,
            y_test=y_test,
            threshold=0.5,
            fraud_types=test_fraud_types,
            tune_threshold=False,
        )

        rnd_elapsed = time.perf_counter() - rnd_start
        cumulative_elapsed = time.perf_counter() - method_start

        round_metrics["round"] = float(rnd)
        round_metrics["round_time_sec"] = float(rnd_elapsed)
        round_metrics["elapsed_time_sec"] = float(cumulative_elapsed)
        history.append(round_metrics)

        print(
            f"[{method}] Round {rnd:02d}/{rounds:02d} | "
            f"F1={round_metrics['f1']:.4f} | Recall={round_metrics['recall']:.4f} | "
            f"Precision={round_metrics['precision']:.4f} | AUC-PR={round_metrics['auc_pr']:.4f} | "
            f"Time={rnd_elapsed:.2f}s"
        )

    total_training_time = time.perf_counter() - method_start
    avg_round_time = total_training_time / max(rounds, 1)

    final_metrics = dict(history[-1])
    final_metrics["training_time_sec"] = float(total_training_time)
    final_metrics["avg_round_time_sec"] = float(avg_round_time)

    history_csv = method_dir / "history.csv"
    fieldnames = list(history[0].keys())
    with open(history_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    metrics_json = method_dir / "metrics.json"
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    save_confusion_matrix_plot(
        metrics=final_metrics,
        method_name=method,
        out_path=method_dir / "confusion_matrix.png",
    )

    print(
        f"[{method}] Terminé en {total_training_time:.2f}s "
        f"(moy. {avg_round_time:.2f}s/round) — F1 final={final_metrics['f1']:.4f}"
    )

    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution séquentielle des méthodes d'agrégation FL.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/aggregations"))
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS + ["all"])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--server-lr", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selected_methods = ALL_METHODS if "all" in args.methods else args.methods

    c1 = load_partition(args.data_dir / "client_1.csv")
    c2 = load_partition(args.data_dir / "client_2.csv")
    c3 = load_partition(args.data_dir / "client_3.csv")
    x_test, y_test, test_ft = load_partition(args.data_dir / "test_global.csv")

    raw_clients = [(c1[0], c1[1]), (c2[0], c2[1]), (c3[0], c3[1])]
    scaled_clients, scaled_test = standardize_splits(raw_clients, x_test)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, float]] = {}

    for method in selected_methods:
        print(f"\n=== Démarrage méthode : {method} ({args.rounds} rounds, {args.local_epochs} epochs/client) ===")
        metrics = run_single_method(
            method=method,
            clients_data=scaled_clients,
            test_data=(scaled_test, y_test, test_ft),
            results_root=args.results_dir,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            mu=args.mu,
            server_lr=args.server_lr,
            beta=args.beta,
            seed=args.seed,
        )
        summary[method] = metrics

    summary_path = args.results_dir / "summary_comparison.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nRésumé comparatif sauvegardé dans : {summary_path}")


if __name__ == "__main__":
    main()