from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def build_balanced_test_17k(
    test_df: pd.DataFrame,
    n_total: int = 17_000,
    fraud_per_type: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Sélectionne n_total lignes de test avec quotas quasi égaux pour fraud_type 1, 2 et 3."""
    if "fraud_type" not in test_df.columns:
        raise KeyError(
            f"La colonne 'fraud_type' est absente. Colonnes disponibles : {list(test_df.columns)}"
        )

    rng = np.random.default_rng(seed)
    fraud_classes = [1, 2, 3]

    # Vérifie les effectifs disponibles par type de fraude afin d'éviter toute erreur de tirage
    counts_by_type = {ft: int((test_df["fraud_type"] == ft).sum()) for ft in fraud_classes}
    effective_per_type = min(fraud_per_type, *counts_by_type.values())

    parts = []
    selected_frauds = 0

    for ft in fraud_classes:
        subset = test_df[test_df["fraud_type"] == ft]
        n_take = min(effective_per_type, len(subset))
        chosen_idx = rng.choice(subset.index.to_numpy(), size=n_take, replace=False)
        parts.append(test_df.loc[chosen_idx])
        selected_frauds += n_take

    n_normal_target = max(0, n_total - selected_frauds)
    normal_subset = test_df[test_df["fraud_type"] == 0]
    n_normal_take = min(n_normal_target, len(normal_subset))
    chosen_normal_idx = rng.choice(
        normal_subset.index.to_numpy(), size=n_normal_take, replace=False
    )
    parts.append(test_df.loc[chosen_normal_idx])

    result = pd.concat(parts, axis=0)
    shuffled = rng.permutation(result.index.to_numpy())
    return result.loc[shuffled].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère un jeu de test de ~17 000 lignes équilibré sur fraud_type (1, 2, 3)."
    )
    parser.add_argument(
        "--input-test",
        type=Path,
        default=Path("data/processed/test_global.csv"),
        help="Chemin vers le CSV de test d'origine.",
    )
    parser.add_argument(
        "--output-test",
        type=Path,
        default=Path("Exp_Test_17k/data_processed/test_17k.csv"),
        help="Chemin de sortie du jeu de test équilibré ~17k.",
    )
    parser.add_argument("--n-total", type=int, default=17_000, help="Nombre total de lignes souhaité.")
    parser.add_argument(
        "--fraud-per-type",
        type=int,
        default=600,
        help="Nombre cible de fraudes par type (1, 2, 3), plafonné au minimum disponible.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire.")
    args = parser.parse_args()

    if not args.input_test.exists():
        raise FileNotFoundError(f"Fichier introuvable : {args.input_test}")

    test_df = pd.read_csv(args.input_test)
    balanced_df = build_balanced_test_17k(
        test_df=test_df,
        n_total=args.n_total,
        fraud_per_type=args.fraud_per_type,
        seed=args.seed,
    )

    args.output_test.parent.mkdir(parents=True, exist_ok=True)
    balanced_df.to_csv(args.output_test, index=False)

    print(f"Sauvegardé : {args.output_test} ({len(balanced_df)} lignes)")
    print("Répartition fraud_type :")
    print(balanced_df["fraud_type"].value_counts().sort_index())


if __name__ == "__main__":
    main()

'''
Total : 17 000 lignes

Type 0 (non-fraude) : 15 317 lignes (~90,1 %)
Type 1 (fraude type 1) : 561 lignes
Type 2 (fraude type 2) : 561 lignes
Type 3 (fraude type 3) : 561 lignes
'''