"""
Préparation des données et partitionnement Non-IID pour un apprentissage fédéré
horizontal (HFL) sur le jeu de données "Credit Card Fraud Detection".

Partitionnement approuvé :
- 3 clients fédérés (Non-IID par type de fraude) :
  * Type 1 (POS / Magasin) : grocery_pos, shopping_pos, misc_pos
  * Type 2 (Net / En ligne) : shopping_net, misc_net, grocery_net
  * Type 3 (Mobilité, services & divers) : gas_transport, travel, entertainment,
    kids_pets, home, food_dining, personal_care, health_fitness

"""

from pathlib import Path
import numpy as np
import pandas as pd


TYPE_1_CATEGORIES = {"grocery_pos", "shopping_pos", "misc_pos"}
TYPE_2_CATEGORIES = {"shopping_net", "misc_net", "grocery_net"}

DROP_COLS = [
    "Unnamed: 0",
    "trans_num",
    "cc_num",
    "first",
    "last",
    "street",
    "city",
    "state",
    "zip",
    "job",
    "dob",
    "trans_date_trans_time",
    "unix_time",
]

# Attribue le type de fraude (1, 2 ou 3) aux transactions frauduleuses (is_fraud == 1)
def assign_fraud_type(df: pd.DataFrame) -> pd.Series:
    fraud_type = pd.Series(0, index=df.index, dtype=int)
    is_fraud = df["is_fraud"] == 1

    fraud_type.loc[is_fraud & df["category"].isin(TYPE_1_CATEGORIES)] = 1
    fraud_type.loc[is_fraud & df["category"].isin(TYPE_2_CATEGORIES)] = 2
    fraud_type.loc[is_fraud & (fraud_type == 0)] = 3
    return fraud_type

# Calcule la distance orthodromique en kilomètres entre deux coordonnées GPS.
def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    radius_km = 6371.0
    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return radius_km * c

# Ajoute les variables temporelles et géographiques sans modifier la logique d'origine.
def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    dt = pd.to_datetime(enriched["trans_date_trans_time"], errors="coerce")
    enriched["hour"] = dt.dt.hour.fillna(0).astype(int)
    enriched["dayofweek"] = dt.dt.dayofweek.fillna(0).astype(int)
    enriched["dist_km"] = haversine_km(
        enriched["lat"],
        enriched["long"],
        enriched["merch_lat"],
        enriched["merch_long"],
    )
    enriched["fraud_type"] = assign_fraud_type(enriched)
    return enriched

# Encode les variables catégorielles en se basant uniquement sur les données d'entraînement.
def encode_and_clean(train_parts: list[pd.DataFrame], test_df: pd.DataFrame) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    combined_train = pd.concat(train_parts, ignore_index=True)

    cat_values = sorted(combined_train["category"].dropna().unique().tolist())
    cat_mapping = {val: idx for idx, val in enumerate(cat_values)}

    gender_values = sorted(combined_train["gender"].dropna().unique().tolist())
    gender_mapping = {val: idx for idx, val in enumerate(gender_values)}

    merchant_freq = combined_train["merchant"].value_counts(normalize=True)

    processed_clients: list[pd.DataFrame] = []
    for part in train_parts:
        p = part.copy()
        p["category_code"] = p["category"].map(cat_mapping).fillna(-1).astype(int)
        p["gender_code"] = p["gender"].map(gender_mapping).fillna(-1).astype(int)
        p["merchant_freq"] = p["merchant"].map(merchant_freq).fillna(0.0).astype(float)
        p = p.drop(columns=[c for c in DROP_COLS + ["merchant", "category", "gender"] if c in p.columns])
        processed_clients.append(p)

    t = test_df.copy()
    t["category_code"] = t["category"].map(cat_mapping).fillna(-1).astype(int)
    t["gender_code"] = t["gender"].map(gender_mapping).fillna(-1).astype(int)
    t["merchant_freq"] = t["merchant"].map(merchant_freq).fillna(0.0).astype(float)
    t = t.drop(columns=[c for c in DROP_COLS + ["merchant", "category", "gender"] if c in t.columns])

    return processed_clients, t

# le pipeline complet de génération des CSV clients et du jeu de test global.
def build_datasets(
    train_path: Path = Path("data/raw/fraudTrain.csv"),
    test_path: Path = Path("data/raw/fraudTest.csv"),
    output_dir: Path = Path("data/processed"),
    n_normal_per_client: int = 12_000,
    max_fraud_per_client: int = 1_800,
    n_normal_test: int = 15_000,
    max_fraud_per_type_test: int = 600,
    random_state: int = 42,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    train_enriched = enrich_features(train_raw)
    test_enriched = enrich_features(test_raw)

    normal_train = train_enriched[train_enriched["is_fraud"] == 0]
    total_normal_needed = 3 * n_normal_per_client
    sampled_normals = normal_train.sample(n=total_normal_needed, random_state=random_state).reset_index(drop=True)

    client_frames: list[pd.DataFrame] = []
    for idx, f_type in enumerate([1, 2, 3]):
        c_normal = sampled_normals.iloc[idx * n_normal_per_client : (idx + 1) * n_normal_per_client]
        c_fraud_pool = train_enriched[(train_enriched["is_fraud"] == 1) & (train_enriched["fraud_type"] == f_type)]
        c_fraud = c_fraud_pool.sample(n=max_fraud_per_client, random_state=random_state + f_type)

        client_df = (
            pd.concat([c_normal, c_fraud], ignore_index=True)
            .sample(frac=1.0, random_state=random_state + 10 * f_type)
            .reset_index(drop=True)
        )
        client_frames.append(client_df)

    normal_test_pool = test_enriched[test_enriched["is_fraud"] == 0]
    test_normal = normal_test_pool.sample(n=n_normal_test, random_state=random_state + 100)

    test_fraud_parts = []
    for f_type in [1, 2, 3]:
        f_pool = test_enriched[(test_enriched["is_fraud"] == 1) & (test_enriched["fraud_type"] == f_type)]
        n_take = min(max_fraud_per_type_test, len(f_pool))
        test_fraud_parts.append(f_pool.sample(n=n_take, random_state=random_state + 200 + f_type))

    test_global = (
        pd.concat([test_normal, *test_fraud_parts], ignore_index=True)
        .sample(frac=1.0, random_state=random_state + 300)
        .reset_index(drop=True)
    )

    processed_clients, processed_test = encode_and_clean(client_frames, test_global)

    for i, p_client in enumerate(processed_clients, start=1):
        out_file = output_dir / f"client_{i}.csv"
        p_client.to_csv(out_file, index=False)
        fraud_rate = p_client["is_fraud"].mean() * 100
        print(f"Sauvegardé {out_file} -> shape={p_client.shape}, taux_fraude={fraud_rate:.2f}%")

    test_out_file = output_dir / "test_global.csv"
    processed_test.to_csv(test_out_file, index=False)
    test_fraud_rate = processed_test["is_fraud"].mean() * 100
    print(f"Sauvegardé {test_out_file} -> shape={processed_test.shape}, taux_fraude={test_fraud_rate:.2f}%")


if __name__ == "__main__":
    build_datasets()



'''
Sauvegardé data\processed\client_1.csv -> shape=(13800, 14), taux_fraude=13.04%
Sauvegardé data\processed\client_2.csv -> shape=(13800, 14), taux_fraude=13.04%
Sauvegardé data\processed\client_3.csv -> shape=(13800, 14), taux_fraude=13.04%
Sauvegardé data\processed\test_global.csv -> shape=(16761, 14), taux_fraude=10.51%
'''