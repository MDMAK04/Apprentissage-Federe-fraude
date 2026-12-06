from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_cm_from_metrics(metrics_path: Path, out_path: Path) -> None:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    tn = int(data["tn"])
    fp = int(data["fp"])
    fn = int(data["fn"])
    tp = int(data["tp"])

    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    method = data.get("method", metrics_path.parent.name)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")

    labels = ["Non-fraude (0)", "Fraude (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion — {method} (Test 17k)")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère confusion_matrix.png pour chaque méthode à partir de metrics.json."
    )
    parser.add_argument(
        "--agg-dir",
        type=Path,
        default=Path("Exp_Test_17k/results/aggregations"),
    )
    args = parser.parse_args()

    count = 0
    for metrics_file in sorted(args.agg_dir.glob("*/metrics.json")):
        out_png = metrics_file.parent / "confusion_matrix.png"
        plot_cm_from_metrics(metrics_file, out_png)
        print(f"Généré : {out_png}")
        count += 1

    print(f"Total matrices générées : {count}")


if __name__ == "__main__":
    main()