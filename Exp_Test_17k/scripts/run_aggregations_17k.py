from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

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
from src.model import (
    build_fraud_mlp,
    get_weights_copy,
    set_seed,
    set_weights_safe,
)

CLIENTS_DIR = Path("data/processed")
TEST_17K_PATH = Path("Exp_Test_17k/data_processed/test_17k.csv")
RESULTS_DIR = Path("Exp_Test_17k/results/aggregations")

METHODS = [
    "fedavg",
    "fedprox",
    "fednova",
    "fedprox_fednova",
    "fedma",
    "fedavgm",
    "scaffold",
]
NON_FEATURE_COLS = {"is_fraud", "fraud_type"}


def load_data_17k(
    clients_dir: Path = CLIENTS_DIR,
    test_path: Path = TEST_17K_PATH,
    num_clients: int = 3,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    clients: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, num_clients + 1):
        c_path = clients_dir / f"client_{i}.csv"
        if not c_path.exists():
            raise FileNotFoundError(f"Fichier client introuvable : {c_path}")
        df_c = pd.read_csv(c_path)
        feat_cols = [c for c in df_c.columns if c not in NON_FEATURE_COLS]
        clients.append((
            df_c[feat_cols].to_numpy(dtype=np.float32),
            df_c["is_fraud"].to_numpy(dtype=np.int32),
        ))

    if not test_path.exists():
        raise FileNotFoundError(f"Fichier test introuvable : {test_path}")
    df_t = pd.read_csv(test_path)
    feat_cols_t = [c for c in df_t.columns if c not in NON_FEATURE_COLS]
    x_test = df_t[feat_cols_t].to_numpy(dtype=np.float32)
    y_test = df_t["is_fraud"].to_numpy(dtype=np.int32)
    ft_test = df_t["fraud_type"].to_numpy(dtype=np.int32) if "fraud_type" in df_t.columns else None
    return clients, (x_test, y_test, ft_test)


def standardize_features(
    clients_xy: List[Tuple[np.ndarray, np.ndarray]],
    x_test: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    x_all = np.vstack([x for x, _ in clients_xy])
    mean = np.mean(x_all, axis=0, keepdims=True).astype(np.float32)
    std = np.std(x_all, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-8, np.float32(1.0), std)
    return [((x - mean) / std, y) for x, y in clients_xy], ((x_test - mean) / std).astype(np.float32)


def eval_metrics(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ft_test: np.ndarray | None,
    batch_size: int = 4096,
    threshold: float = 0.5,
) -> Dict[str, float | int | None]:
    logits = model.predict(x_test, batch_size=batch_size, verbose=0)
    probs = tf.nn.sigmoid(logits).numpy().reshape(-1)
    if not np.all(np.isfinite(probs)):
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    y_pred = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    out: Dict[str, float | int | None] = {
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "auc_roc": float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0,
        "auc_pr": float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    if ft_test is not None:
        for ft in (1, 2, 3):
            mask = (y_test == 1) & (ft_test == ft)
            out[f"recall_type_{ft}"] = (
                float(recall_score(y_test[mask], y_pred[mask], zero_division=0))
                if np.any(mask)
                else None
            )
    return out


def plot_aggregation_results(results_dir: Path, summary_map: Dict[str, Dict], histories: Dict[str, pd.DataFrame]) -> None:
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method, m in summary_map.items():
        rows.append({
            "method": method,
            "f1": round(float(m.get("f1", np.nan)), 4),
            "precision": round(float(m.get("precision", np.nan)), 4),
            "recall": round(float(m.get("recall", np.nan)), 4),
            "accuracy": round(float(m.get("accuracy", np.nan)), 4),
            "auc_roc": round(float(m.get("auc_roc", np.nan)), 4),
            "auc_pr": round(float(m.get("auc_pr", np.nan)), 4),
            "recall_type_1": round(float(m.get("recall_type_1", np.nan)), 4),
            "recall_type_2": round(float(m.get("recall_type_2", np.nan)), 4),
            "recall_type_3": round(float(m.get("recall_type_3", np.nan)), 4),
            "training_time_sec": round(float(m.get("training_time_sec", np.nan)), 2),
            "avg_round_time_sec": round(float(m.get("avg_round_time_sec", np.nan)), 3),
        })
    df_table = pd.DataFrame(rows)
    df_table.to_csv(plots_dir / "comparison_table.csv", index=False)

    # 1. Convergence F1 & AUC-PR
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method, df in histories.items():
        axes[0].plot(df["round"], df["f1"], marker="o", markersize=3, linewidth=1.6, label=method)
        axes[1].plot(df["round"], df["auc_pr"], marker="o", markersize=3, linewidth=1.6, label=method)
    axes[0].set_title("Convergence du F1-score par round (Test 17k)")
    axes[0].set_xlabel("Round fédéré")
    axes[0].set_ylabel("F1-score")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Convergence de l'AUC-PR par round (Test 17k)")
    axes[1].set_xlabel("Round fédéré")
    axes[1].set_ylabel("AUC-PR")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "convergence_f1_aucpr.png", dpi=150)
    plt.close(fig)

    # 2. Barres performances finales
    methods = df_table["method"].tolist()
    metrics_cols = ["f1", "precision", "recall", "auc_pr"]
    x = np.arange(len(methods))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for idx, col in enumerate(metrics_cols):
        vals = df_table[col].to_numpy(dtype=float)
        bars = ax.bar(x + (idx - 1.5) * width, vals, width=width, label=col.upper())
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Performances finales par algorithme d'agrégation (Test 17k)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "final_performance_bars.png", dpi=150)
    plt.close(fig)

    # 3. Temps d'entraînement
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    total_times = df_table["training_time_sec"].to_numpy(dtype=float)
    avg_times = df_table["avg_round_time_sec"].to_numpy(dtype=float)
    bars0 = axes[0].bar(methods, total_times, color="#2b6cb0")
    axes[0].set_title("Temps total d'entraînement (s) - Test 17k")
    axes[0].set_ylabel("Temps total (s)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar in bars0:
        h = bar.get_height()
        if not np.isnan(h):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", fontsize=8)

    bars1 = axes[1].bar(methods, avg_times, color="#2f855a")
    axes[1].set_title("Temps moyen par round (s) - Test 17k")
    axes[1].set_ylabel("Temps / round (s)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar in bars1:
        h = bar.get_height()
        if not np.isnan(h):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "training_time_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agrégations FL + plots sur test_17k.csv.")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    clients_raw, (x_test_raw, y_test, ft_test) = load_data_17k()
    clients_data, x_test = standardize_features(clients_raw, x_test_raw)
    input_dim = clients_data[0][0].shape[1]
    sample_counts = [int(len(y)) for _, y in clients_data]

    summary_map: Dict[str, Dict] = {}
    histories: Dict[str, pd.DataFrame] = {}

    for method in args.methods:
        print(f"=== Démarrage méthode : {method} ({args.rounds} rounds, {args.local_epochs} epochs/client) ===")
        set_seed(args.seed)
        global_model = build_fraud_mlp(input_dim=input_dim, learning_rate=args.lr)
        local_model = build_fraud_mlp(input_dim=input_dim, learning_rate=args.lr)
        server_w = get_weights_copy(global_model)
        momentum = None
        ctrl_global = init_scaffold_controls(server_w)
        ctrl_clients = [init_scaffold_controls(server_w) for _ in clients_data]

        hist_rows: List[Dict] = []
        t_start_method = time.perf_counter()

        for r in range(1, args.rounds + 1):
            t_r = time.perf_counter()
            set_weights_safe(global_model, server_w)
            client_w_list = []
            steps_list = []
            delta_c_list = []

            for idx, (cx, cy) in enumerate(clients_data):
                if method in ("fedprox", "fedprox_fednova"):
                    res_loc = train_client_fedprox(
                        model=local_model,
                        global_weights=server_w,
                        x_train=cx,
                        y_train=cy,
                        epochs=args.local_epochs,
                        batch_size=args.batch_size,
                        learning_rate=args.lr,
                        mu=args.mu,
                    )
                    client_w_list.append(res_loc["weights"])
                    steps_list.append(int(res_loc["steps"]))
                elif method == "scaffold":
                    res_loc = train_client_scaffold(
                        model=local_model,
                        global_weights=server_w,
                        c_global=ctrl_global,
                        c_local=ctrl_clients[idx],
                        x_train=cx,
                        y_train=cy,
                        epochs=args.local_epochs,
                        batch_size=args.batch_size,
                        learning_rate=args.lr,
                    )
                    client_w_list.append(res_loc["weights"])
                    ctrl_clients[idx] = res_loc["c_local"]
                    delta_c_list.append(res_loc["delta_c"])
                    steps_list.append(int(res_loc["steps"]))
                else:
                    set_weights_safe(local_model, server_w)
                    local_model.fit(cx, cy, epochs=args.local_epochs, batch_size=args.batch_size, shuffle=True, verbose=0)
                    client_w_list.append(get_weights_copy(local_model))
                    steps_list.append(args.local_epochs * max(1, int(np.ceil(len(cy) / args.batch_size))))

            if method == "fedavg":
                server_w = fedavg(client_w_list, sample_counts)
            elif method == "fedprox":
                server_w = fedavg(client_w_list, sample_counts)
            elif method == "fednova":
                server_w = fednova(server_w, client_w_list, sample_counts, steps_list)
            elif method == "fedprox_fednova":
                server_w = fedprox_fednova(server_w, client_w_list, sample_counts, steps_list)
            elif method == "fedma":
                server_w = fedma(server_w, client_w_list, sample_counts)
            elif method == "fedavgm":
                server_w, momentum = fedavgm(server_w, client_w_list, sample_counts, momentum, beta=args.beta)
            elif method == "scaffold":
                server_w, ctrl_global = scaffold_aggregate(
                    server_w, ctrl_global, client_w_list, delta_c_list, sample_counts
                )
            else:
                raise ValueError(f"Méthode inconnue : {method}")

            round_time = time.perf_counter() - t_r
            set_weights_safe(global_model, server_w)
            m = eval_metrics(global_model, x_test, y_test, ft_test)
            m["round"] = r
            m["round_time_sec"] = round(round_time, 4)
            hist_rows.append(m)
            print(
                f"[{method}] Round {r:02d}/{args.rounds} | F1={m['f1']:.4f} | "
                f"Recall={m['recall']:.4f} | Precision={m['precision']:.4f} | "
                f"AUC-PR={m['auc_pr']:.4f} | Time={round_time:.2f}s"
            )

        total_time = time.perf_counter() - t_start_method
        avg_round_time = total_time / max(1, args.rounds)

        m_dir = args.results_dir / method
        m_dir.mkdir(parents=True, exist_ok=True)
        df_hist = pd.DataFrame(hist_rows)
        df_hist.to_csv(m_dir / "history.csv", index=False)
        histories[method] = df_hist

        final_summary = dict(hist_rows[-1])
        final_summary["method"] = method
        final_summary["training_time_sec"] = round(total_time, 2)
        final_summary["avg_round_time_sec"] = round(avg_round_time, 4)
        (m_dir / "metrics.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
        summary_map[method] = final_summary

    (args.results_dir / "summary_comparison.json").write_text(json.dumps(summary_map, indent=2), encoding="utf-8")
    plot_aggregation_results(args.results_dir, summary_map, histories)
    print(f"Terminé. Résultats et plots dans : {args.results_dir}")


if __name__ == "__main__":
    main()