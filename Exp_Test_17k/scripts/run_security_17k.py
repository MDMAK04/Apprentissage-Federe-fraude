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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.attacks import (
    apply_backdoor_trigger,
    apply_data_poisoning,
    apply_model_poisoning_flat,
    poison_dataset_backdoor,
)
from src.defenses import aggregate_with_defense
from src.model import (
    build_fraud_mlp,
    get_flat_weights,
    set_flat_weights,
    set_seed,
)

CLIENTS_DIR = Path("data/processed")
TEST_17K_PATH = Path("Exp_Test_17k/data_processed/test_17k.csv")
RESULTS_DIR = Path("Exp_Test_17k/results/security")

ATTACKS = ["none", "data_poisoning", "backdoor", "model_poisoning"]
DEFENSES = ["none", "gradient_clipping", "krum", "median"]
NON_FEATURE_COLS = {"is_fraud", "fraud_type"}


def load_security_data_17k(
    clients_dir: Path = CLIENTS_DIR,
    test_path: Path = TEST_17K_PATH,
    num_clients: int = 3,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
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
    return clients, (
        df_t[feat_cols_t].to_numpy(dtype=np.float32),
        df_t["is_fraud"].to_numpy(dtype=np.int32),
    )


def standardize_features(
    clients_xy: List[Tuple[np.ndarray, np.ndarray]],
    x_test: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    x_all = np.vstack([x for x, _ in clients_xy])
    mean = np.mean(x_all, axis=0, keepdims=True).astype(np.float32)
    std = np.std(x_all, axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-8, np.float32(1.0), std)
    return [((x - mean) / std, y) for x, y in clients_xy], ((x_test - mean) / std).astype(np.float32)


def evaluate_global_model(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    attack_name: str,
    batch_size: int = 8192,
    threshold: float = 0.5,
) -> Dict[str, float | None]:
    logits = model.predict(x_test, batch_size=batch_size, verbose=0)
    probs = tf.nn.sigmoid(logits).numpy().reshape(-1)
    if not np.all(np.isfinite(probs)):
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    y_pred = (probs >= threshold).astype(np.int32)

    metrics: Dict[str, float | None] = {
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "auc_pr": float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0,
        "backdoor_asr": None,
    }

    if attack_name == "backdoor":
        fraud_mask = y_test == 1
        if np.any(fraud_mask):
            x_trig = apply_backdoor_trigger(x_test[fraud_mask])
            trig_logits = model.predict(x_trig, batch_size=batch_size, verbose=0)
            trig_probs = tf.nn.sigmoid(trig_logits).numpy().reshape(-1)
            if not np.all(np.isfinite(trig_probs)):
                trig_probs = np.nan_to_num(trig_probs, nan=0.0, posinf=1.0, neginf=0.0)
            metrics["backdoor_asr"] = float(np.mean(trig_probs < threshold))
        else:
            metrics["backdoor_asr"] = 0.0

    return metrics


def _plot_heatmap(matrix: pd.DataFrame, title: str, cbar_label: str, out_path: Path, vmin=0.0, vmax=None) -> None:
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
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                color="white" if (not np.isnan(val) and val < 0.35) else "black",
                fontsize=9,
            )

    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_security_results(results_dir: Path, all_results: List[Dict]) -> None:
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in all_results:
        fm = item.get("final_metrics", {}) or {}
        rows.append({
            "run_id": item.get("run_id"),
            "attack": item.get("attack"),
            "defense": item.get("defense"),
            "f1": fm.get("f1", 0.0),
            "recall": fm.get("recall", 0.0),
            "precision": fm.get("precision", 0.0),
            "auc_pr": fm.get("auc_pr", 0.0),
            "backdoor_asr": fm.get("backdoor_asr"),
            "duration_sec": item.get("duration_sec"),
        })

    df = pd.DataFrame(rows)
    df["attack"] = pd.Categorical(df["attack"], categories=ATTACKS, ordered=True)
    df["defense"] = pd.Categorical(df["defense"], categories=DEFENSES, ordered=True)
    df = df.sort_values(["attack", "defense"]).reset_index(drop=True)
    df.to_csv(plots_dir / "security_comparison_table.csv", index=False)

    f1_mat = df.pivot(index="attack", columns="defense", values="f1")
    auc_mat = df.pivot(index="attack", columns="defense", values="auc_pr")

    _plot_heatmap(
        f1_mat,
        title="Matrice F1-score (Attaques × Défenses) - Test 17k",
        cbar_label="F1-score",
        out_path=plots_dir / "heatmap_f1.png",
        vmin=0.0,
        vmax=max(0.35, float(f1_mat.max().max())),
    )
    _plot_heatmap(
        auc_mat,
        title="Matrice AUC-PR (Attaques × Défenses) - Test 17k",
        cbar_label="AUC-PR",
        out_path=plots_dir / "heatmap_auc_pr.png",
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
        ax.set_title("Taux de succès du Backdoor (ASR) selon la défense - Test 17k")
        for idx, v in enumerate(bd_df["backdoor_asr"].astype(float)):
            ax.text(idx, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(plots_dir / "backdoor_asr_by_defense.png", dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="16 scénarios sécurité + plots sur test_17k.csv.")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--malicious-client-idx", type=int, default=0)
    parser.add_argument("--clip-max-norm", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    clients_raw, (x_test_raw, y_test) = load_security_data_17k()
    clients_data, x_test = standardize_features(clients_raw, x_test_raw)
    input_dim = clients_data[0][0].shape[1]
    client_sizes = [float(len(cy)) for _, cy in clients_data]

    scenarios = [
        {"run_id": f"atk_{atk}__def_{dfn}", "attack": atk, "defense": dfn}
        for atk in ATTACKS
        for dfn in DEFENSES
    ]
    all_results: List[Dict] = []

    for idx, sc in enumerate(scenarios, start=1):
        out_file = args.results_dir / f"{sc['run_id']}.json"
        if out_file.exists():
            all_results.append(json.loads(out_file.read_text(encoding="utf-8")))
            print(f"[{idx}/{len(scenarios)}] Déjà fait -> {sc['run_id']}")
            continue

        set_seed(args.seed)
        t0 = time.time()
        attack = sc["attack"]
        defense = sc["defense"]

        prepared_clients = []
        for c_idx, (cx, cy) in enumerate(clients_data):
            if attack == "data_poisoning" and c_idx == args.malicious_client_idx:
                cx_m, cy_m = apply_data_poisoning(cx, cy, poison_rate=0.5, seed=args.seed + c_idx)
            elif attack == "backdoor" and c_idx == args.malicious_client_idx:
                cx_m, cy_m = poison_dataset_backdoor(cx, cy, poison_rate=0.3, seed=args.seed + c_idx)
            else:
                cx_m, cy_m = cx, cy
            prepared_clients.append((cx_m, cy_m))

        global_model = build_fraud_mlp(input_dim=input_dim)
        local_model = build_fraud_mlp(input_dim=input_dim)
        history = []

        for r in range(1, args.rounds + 1):
            global_flat = get_flat_weights(global_model)
            client_flats = []

            for c_idx, (cx, cy) in enumerate(prepared_clients):
                set_flat_weights(local_model, global_flat)
                local_model.fit(cx, cy, epochs=args.local_epochs, batch_size=args.batch_size, shuffle=True, verbose=0)
                c_flat = get_flat_weights(local_model)
                if attack == "model_poisoning" and c_idx == args.malicious_client_idx:
                    c_flat = apply_model_poisoning_flat(
                        malicious_flat_weights=c_flat,
                        global_flat_weights=global_flat,
                        scale=-5.0,
                        mode="scale_delta",
                    )
                client_flats.append(c_flat)

            new_global_flat = aggregate_with_defense(
                defense_name=defense,
                client_flat_weights=client_flats,
                client_weights=client_sizes,
                reference_flat=global_flat,
                clip_max_norm=args.clip_max_norm,
                num_malicious=1,
            )
            set_flat_weights(global_model, new_global_flat)

            rm = evaluate_global_model(global_model, x_test, y_test, attack_name=attack)
            rm["round"] = r
            history.append(rm)

        elapsed = round(time.time() - t0, 2)
        res = {
            "run_id": sc["run_id"],
            "attack": attack,
            "defense": defense,
            "duration_sec": elapsed,
            "final_metrics": history[-1],
            "history": history,
        }
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        all_results.append(res)
        (args.results_dir / "security_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        fm = res["final_metrics"]
        print(
            f"[{idx}/{len(scenarios)}] Terminé en {elapsed}s | {sc['run_id']} | "
            f"F1={fm['f1']:.4f} | Recall={fm['recall']:.4f} | AUC-PR={fm['auc_pr']:.4f}"
        )

    plot_security_results(args.results_dir, all_results)
    print(f"Terminé. Résultats et plots dans : {args.results_dir}")


if __name__ == "__main__":
    main()