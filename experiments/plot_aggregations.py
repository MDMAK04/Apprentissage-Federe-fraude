"""
Génère les visualisations et le tableau récapitulatif pour comparer les algorithmes
d'agrégation fédérée selon :
1. Les performances de classification (F1, Precision, Recall, Accuracy, AUC-PR, AUC-ROC)
2. La convergence au fil des rounds (history.csv)
3. Le temps d'entraînement (training_time_sec / avg_round_time_sec)
"""


import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_summary_and_histories(results_dir: Path) -> tuple[Dict[str, Dict[str, float]], Dict[str, pd.DataFrame]]:
    summary_path = results_dir / "summary_comparison.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {summary_path}")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary: Dict[str, Dict[str, float]] = json.load(f)

    histories: Dict[str, pd.DataFrame] = {}
    for method in summary.keys():
        hist_path = results_dir / method / "history.csv"
        if hist_path.exists():
            histories[method] = pd.read_csv(hist_path)

    return summary, histories


def build_comparison_table(summary: Dict[str, Dict[str, float]], out_csv: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for method, m in summary.items():
        rows.append(
            {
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
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def plot_convergence(histories: Dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for method, df in histories.items():
        if "round" in df.columns and "f1" in df.columns:
            axes[0].plot(df["round"], df["f1"], marker="o", markersize=3, linewidth=1.6, label=method)
        if "round" in df.columns and "auc_pr" in df.columns:
            axes[1].plot(df["round"], df["auc_pr"], marker="o", markersize=3, linewidth=1.6, label=method)

    axes[0].set_title("Convergence du F1-score par round")
    axes[0].set_xlabel("Round fédéré")
    axes[0].set_ylabel("F1-score")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Convergence de l'AUC-PR par round")
    axes[1].set_xlabel("Round fédéré")
    axes[1].set_ylabel("AUC-PR")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_final_metrics(df_table: pd.DataFrame, out_path: Path) -> None:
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
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.01,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Performances finales par algorithme d'agrégation")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_time(df_table: pd.DataFrame, out_path: Path) -> None:
    if df_table["training_time_sec"].isna().all():
        return

    methods = df_table["method"].tolist()
    total_times = df_table["training_time_sec"].to_numpy(dtype=float)
    avg_times = df_table["avg_round_time_sec"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    bars0 = axes[0].bar(methods, total_times, color="#2b6cb0")
    axes[0].set_title("Temps total d'entraînement (secondes)")
    axes[0].set_ylabel("Temps total (s)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar in bars0:
        h = bar.get_height()
        if not np.isnan(h):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", fontsize=8)

    bars1 = axes[1].bar(methods, avg_times, color="#2f855a")
    axes[1].set_title("Temps moyen par round (secondes)")
    axes[1].set_ylabel("Temps / round (s)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar in bars1:
        h = bar.get_height()
        if not np.isnan(h):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse et graphiques des méthodes d'agrégation FL.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/aggregations"))
    args = parser.parse_args()

    summary, histories = load_summary_and_histories(args.results_dir)
    plots_dir = args.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_table = build_comparison_table(summary, plots_dir / "comparison_table.csv")
    plot_convergence(histories, plots_dir / "convergence_f1_aucpr.png")
    plot_final_metrics(df_table, plots_dir / "final_performance_bars.png")
    plot_training_time(df_table, plots_dir / "training_time_comparison.png")

    print(df_table.to_string(index=False))
    print(f"\nGraphiques et tableau sauvegardés dans : {plots_dir}")


if __name__ == "__main__":
    main()