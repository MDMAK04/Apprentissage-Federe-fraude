from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUMMARY_PATH = Path("results/security/security_summary.json")
PLOTS_DIR = Path("results/security/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ATTACK_ORDER = ["none", "data_poisoning", "backdoor", "model_poisoning"]
DEFENSE_ORDER = ["none", "gradient_clipping", "krum", "median"]


def load_summary(path: Path = SUMMARY_PATH) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        fm = item.get("final_metrics", {}) or {}
        rows.append(
            {
                "run_id": item.get("run_id"),
                "attack": item.get("attack"),
                "defense": item.get("defense"),
                "f1": fm.get("f1", 0.0),
                "recall": fm.get("recall", 0.0),
                "precision": fm.get("precision", 0.0),
                "auc_pr": fm.get("auc_pr", 0.0),
                "backdoor_asr": fm.get("backdoor_asr"),
                "duration_sec": item.get("duration_sec"),
            }
        )

    df = pd.DataFrame(rows)
    df["attack"] = pd.Categorical(df["attack"], categories=ATTACK_ORDER, ordered=True)
    df["defense"] = pd.Categorical(df["defense"], categories=DEFENSE_ORDER, ordered=True)
    return df.sort_values(["attack", "defense"]).reset_index(drop=True)


def plot_heatmap(matrix: pd.DataFrame, title: str, cbar_label: str, out_path: Path, vmin=0.0, vmax=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    data = matrix.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=20, ha="right")
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel("Défense")
    ax.set_ylabel("Attaque")
    ax.set_title(title)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt = "—" if np.isnan(val) else f"{val:.4f}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if (not np.isnan(val) and val < 0.35) else "black", fontsize=9)

    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    df = load_summary()
    print(f"Nombre de scénarios chargés : {len(df)}")

    table_csv = PLOTS_DIR / "security_comparison_table.csv"
    df.to_csv(table_csv, index=False)

    f1_mat = df.pivot(index="attack", columns="defense", values="f1")
    auc_mat = df.pivot(index="attack", columns="defense", values="auc_pr")

    plot_heatmap(
        f1_mat,
        title="Matrice F1-score (Attaques × Défenses)",
        cbar_label="F1-score",
        out_path=PLOTS_DIR / "heatmap_f1.png",
        vmin=0.0,
        vmax=max(0.35, float(f1_mat.max().max())),
    )

    plot_heatmap(
        auc_mat,
        title="Matrice AUC-PR (Attaques × Défenses)",
        cbar_label="AUC-PR",
        out_path=PLOTS_DIR / "heatmap_auc_pr.png",
        vmin=0.0,
        vmax=max(0.35, float(auc_mat.max().max())),
    )

    bd_df = df[df["attack"] == "backdoor"].copy()
    if not bd_df.empty and bd_df["backdoor_asr"].notna().any():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(bd_df["defense"].astype(str), bd_df["backdoor_asr"].astype(float))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Backdoor ASR")
        ax.set_xlabel("Défense")
        ax.set_title("Taux de succès du Backdoor (ASR) selon la défense")
        for idx, v in enumerate(bd_df["backdoor_asr"].astype(float)):
            ax.text(idx, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "backdoor_asr_by_defense.png", dpi=200)
        plt.close(fig)

    print(f"Graphiques sauvegardés dans : {PLOTS_DIR}")


if __name__ == "__main__":
    main()