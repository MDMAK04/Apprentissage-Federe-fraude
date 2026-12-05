from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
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

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/security")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ATTACKS = ["none", "data_poisoning", "backdoor", "model_poisoning"]
DEFENSES = ["none", "gradient_clipping", "krum", "median"]

TARGET_COL = "is_fraud"
NON_FEATURE_COLS = {"is_fraud", "fraud_type"}


def _split_xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if TARGET_COL not in df.columns:
        raise KeyError(f"Colonne cible '{TARGET_COL}' absente. Colonnes : {list(df.columns)}")
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    x = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[TARGET_COL].to_numpy(dtype=np.int32)
    return x, y


def load_federated_datasets(
    data_dir: Path = DATA_DIR,
    num_clients: int = 3,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
    clients: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, num_clients + 1):
        c_path = data_dir / f"client_{i}.csv"
        if not c_path.exists():
            raise FileNotFoundError(f"Fichier client introuvable : {c_path}")
        c_df = pd.read_csv(c_path)
        clients.append(_split_xy(c_df))

    test_path = data_dir / "test_global.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Fichier test introuvable : {test_path}")
    test_df = pd.read_csv(test_path)
    x_test, y_test = _split_xy(test_df)

    return clients, (x_test, y_test)


def evaluate_global_model(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    attack_name: str,
    batch_size: int = 8192,
    threshold: float = 0.5,
) -> Dict[str, float | None]:
    import tensorflow as tf

    logits = model.predict(x_test, batch_size=batch_size, verbose=0)
    probs = tf.nn.sigmoid(logits).numpy().reshape(-1)

    if not np.all(np.isfinite(probs)):
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)

    y_pred = (probs >= threshold).astype(np.int32)

    metrics: Dict[str, float | None] = {
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "auc_pr": float(average_precision_score(y_test, probs)),
        "backdoor_asr": None,
    }

    # Taux de succès du backdoor : fraction des fraudes déclenchées prédites comme non-fraude (0)
    if attack_name == "backdoor":
        fraud_mask = y_test == 1
        if np.any(fraud_mask):
            x_triggered = apply_backdoor_trigger(x_test[fraud_mask])
            trig_logits = model.predict(x_triggered, batch_size=batch_size, verbose=0)
            trig_probs = tf.nn.sigmoid(trig_logits).numpy().reshape(-1)
            evaded = trig_probs < threshold
            metrics["backdoor_asr"] = float(np.mean(evaded))
        else:
            metrics["backdoor_asr"] = 0.0

    return metrics


def build_scenarios() -> List[Dict[str, str]]:
    """Génère les 16 scénarios : 1 + 3 + 9 + 3."""
    return [
        {
            "run_id": f"atk_{attack}__def_{defense}",
            "attack": attack,
            "defense": defense,
        }
        for attack in ATTACKS
        for defense in DEFENSES
    ]


def run_single_scenario(
    scenario: Dict[str, str],
    clients_data: List[Tuple[np.ndarray, np.ndarray]],
    test_data: Tuple[np.ndarray, np.ndarray],
    rounds: int = 30,
    local_epochs: int = 3,
    batch_size: int = 256,
    eval_batch_size: int = 8192,
    malicious_client_idx: int = 0,
    clip_max_norm: float = 2.0,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    t0 = time.time()

    attack = scenario["attack"]
    defense = scenario["defense"]
    x_test, y_test = test_data
    input_dim = clients_data[0][0].shape[1]

    # Préparation des datasets clients (empoisonnement éventuel des données du client malveillant)
    prepared_clients: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx, (cx, cy) in enumerate(clients_data):
        if attack == "data_poisoning" and idx == malicious_client_idx:
            cx_mod, cy_mod = apply_data_poisoning(cx, cy, poison_rate=0.5, seed=seed + idx)
        elif attack == "backdoor" and idx == malicious_client_idx:
            cx_mod, cy_mod = poison_dataset_backdoor(cx, cy, poison_rate=0.3, seed=seed + idx)
        else:
            cx_mod, cy_mod = cx, cy
        prepared_clients.append((cx_mod, cy_mod))

    client_sizes = [float(len(cy)) for _, cy in prepared_clients]

    # Modèle global serveur + modèle local réutilisé par client
    global_model = build_fraud_mlp(input_dim=input_dim)
    local_model = build_fraud_mlp(input_dim=input_dim)

    history: List[Dict] = []

    for r in range(1, rounds + 1):
        global_flat = get_flat_weights(global_model)
        client_flats: List[np.ndarray] = []

        for idx, (cx, cy) in enumerate(prepared_clients):
            set_flat_weights(local_model, global_flat)
            local_model.fit(
                cx,
                cy,
                epochs=local_epochs,
                batch_size=batch_size,
                shuffle=True,
                verbose=0,
            )
            c_flat = get_flat_weights(local_model)

            if attack == "model_poisoning" and idx == malicious_client_idx:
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
            clip_max_norm=clip_max_norm,
            num_malicious=1,
        )
        set_flat_weights(global_model, new_global_flat)

        round_metrics = evaluate_global_model(
            global_model,
            x_test,
            y_test,
            attack_name=attack,
            batch_size=eval_batch_size,
        )
        round_metrics["round"] = r
        history.append(round_metrics)

    final_metrics = history[-1] if history else {}
    elapsed = round(time.time() - t0, 2)

    return {
        "run_id": scenario["run_id"],
        "attack": attack,
        "defense": defense,
        "malicious_client": malicious_client_idx + 1 if attack != "none" else None,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "duration_sec": elapsed,
        "final_metrics": final_metrics,
        "history": history,
    }


def main() -> None:
    scenarios = build_scenarios()
    print(f"Total scénarios prévus : {len(scenarios)}")

    clients_data, test_data = load_federated_datasets()
    all_results: List[Dict] = []

    for idx, sc in enumerate(scenarios, start=1):
        out_file = RESULTS_DIR / f"{sc['run_id']}.json"

        if out_file.exists():
            print(f"[{idx}/{len(scenarios)}] Déjà présent -> {sc['run_id']}")
            with open(out_file, "r", encoding="utf-8") as f:
                all_results.append(json.load(f))
            continue

        print(f"[{idx}/{len(scenarios)}] Démarrage -> {sc['run_id']}")
        res = run_single_scenario(sc, clients_data, test_data)

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

        all_results.append(res)
        with open(RESULTS_DIR / "security_summary.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        fm = res["final_metrics"]
        print(
            f"[{idx}/{len(scenarios)}] Terminé en {res['duration_sec']}s | "
            f"F1={fm.get('f1'):.4f} | Recall={fm.get('recall'):.4f} | AUC-PR={fm.get('auc_pr'):.4f}"
        )


if __name__ == "__main__":
    main()