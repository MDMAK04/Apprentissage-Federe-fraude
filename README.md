# Détection de Fraude Bancaire par Apprentissage Fédéré Horizontal (FL) : Performance, Convergence et Robustesse Adversariale

Ce dépôt présente une étude expérimentale d'**apprentissage fédéré horizontal (Horizontal Federated Learning)** appliquée à la détection de transactions bancaires frauduleuses sur des données partitionnées de manière **Non-IID** entre **3 clients** (`client_1.csv`, `client_2.csv`, `client_3.csv`).

Il réunit :
- l'étude principale sur le jeu de test global (`test_global.csv`) : **7 algorithmes d'agrégation** sur 30 rounds et **16 scénarios de sécurité** (4 attaques × 4 défenses) ;
- l'adaptation expérimentale **`Exp_Test_17k/`**, qui évalue les mêmes protocoles sur un jeu de test équilibré de **17 000 lignes** (`test_17k.csv` : **15 317 transactions normales** et **561 fraudes par type `1`, `2` et `3`**, soit **1 683 fraudes**) afin d'analyser l'impact d'une répartition équilibrée des types de fraude et de comparer les deux régimes.

---

## 1. Architecture du Projet

```text
Project/
├── data/
│   └── processed/                          # Données prétraitées Non-IID (client_1..3 + test_global.csv)
├── experiments/
│   ├── run_aggregations.py                 # Benchmark des 7 algorithmes d'agrégation (30 rounds)
│   ├── plot_aggregations.py                # Courbes de convergence et comparatifs de temps
│   ├── run_security.py                     # Matrice expérimentale 4 Attaques × 4 Défenses (16 scénarios)
│   └── plot_security.py                    # Heatmaps (F1, AUC-PR) et graphiques Backdoor ASR
├── Exp_Test_17k/                           # Adaptation d'évaluation sur jeu de test équilibré 17k
│   ├── data_processed/
│   │   └── test_17k.csv                    # 17 000 lignes (15 317 normales + 561 par fraud_type 1, 2, 3)
│   ├── results/
│   │   ├── aggregations/                   # Résultats agrégations sur test_17k.csv + plots/ + matrices
│   │   └── security/                       # Résultats 16 scénarios sur test_17k.csv + plots/
│   └── scripts/
│       ├── make_test_17k.py                # Création du jeu de test équilibré sur fraud_type 1, 2, 3
│       ├── run_aggregations_17k.py         # Benchmark 7 agrégations sur test_17k.csv
│       ├── run_security_17k.py             # 16 scénarios sécurité sur test_17k.csv
│       └── plot_confusion_matrices_17k.py  # Génération de confusion_matrix.png par méthode
├── notebooks/
│   └── Fraud_dataset.ipynb                 # Exploration (EDA), ingénierie des variables et partition Non-IID
├── results/
│   ├── eda_*.png                           # Visualisations exploratoires des motifs de fraude
│   ├── aggregations/                       # Résultats du benchmark principal + matrices de confusion
│   └── security/                           # Résultats des 16 scénarios principaux + plots/
├── src/
│   ├── model.py                            # Architecture MLP et manipulation des poids aplatis
│   ├── aggregations.py                     # Implémentation des 7 stratégies d'agrégation
│   ├── attacks.py                          # Data Poisoning, Backdoor Trigger et Model Poisoning
│   └── defenses.py                         # Gradient Clipping, Krum et Coordinate-wise Median
├── README.md
└── requirements.txt
```

---

## 2. Données, Méthodologie et Adaptation `Exp_Test_17k/`

### 2.1. Problématique des données
1. **Déséquilibre extrême des classes** : Sur `test_global.csv` (~555 719 transactions), les fraudes représentent environ **0,39 %** (`2 145` fraudes contre `553 574` transactions légitimes). L'*Accuracy* seule étant trompeuse, nous suivons principalement l'**AUC-PR**, le **F1-score**, le **Recall**, la **Precision** et le rappel par type de fraude.
2. **Partitionnement Non-IID** : Les données sont réparties entre **3 clients** aux distributions distinctes afin de simuler un apprentissage fédéré horizontal sans partage des données brutes.
3. **Typologies de fraude (`fraud_type`)** : Les fraudes se répartissent sur plusieurs types (`Type 1`, `Type 2`, `Type 3`), ce qui justifie un suivi détaillé du rappel par classe de fraude.

### 2.2. Analyse Exploratoire (EDA)

| Distribution des montants (`Amt`) | Fraudes par heure de la journée |
| :---: | :---: |
| ![EDA Montants](results/eda_amt_kde.png) | ![EDA Heures](results/eda_fraud_by_hour.png) |

| Fraudes par jour de la semaine | Détail par catégorie marchande |
| :---: | :---: |
| ![EDA Jours](results/eda_fraud_by_dayofweek.png) | ![EDA Catégories](results/eda_categories_detail.png) |

### 2.3. Choix techniques et ajout de `Exp_Test_17k/`
- **Modèle et protocole** : Réseau `Fraud MLP` entraîné sur **30 rounds** avec **3 époques locales** par client (`batch_size = 256`, seuil $\tau = 0.5$) et gardes-fous numériques (`np.nan_to_num`) lors de l'évaluation pour gérer les divergences sous attaque.
- **Adaptation `test_17k.csv` (`make_test_17k.py`)** : Pour disposer d'un jeu de test plus léger et avec un effectif identique pour les 3 types de fraude, `make_test_17k.py` tire **561 échantillons sans remise pour chaque `fraud_type` (`1`, `2`, `3`)** (soit `1 683` fraudes) et complète avec **15 317 transactions normales (`0`)** pour former **17 000 lignes** mélangées (`seed = 42`), tout en conservant les mêmes partitions clients et fonctions d'agrégation/attaque/défense.
- **Matrices de confusion post-entraînement (`plot_confusion_matrices_17k.py`)** : Génère `confusion_matrix.png` dans le dossier de chaque méthode d'agrégation (`Exp_Test_17k/results/aggregations/<methode>/confusion_matrix.png`) à partir des valeurs `tp`, `fp`, `tn`, `fn` enregistrées dans `metrics.json`.

---

## 3. Agrégations Fédérées (7 Algorithmes)

### 3.1. Résultats sur le jeu de test global (`results/aggregations/`)

| Algorithme | F1-Score | Precision | Recall | AUC-PR | Temps Total (s) | Temps Moyen / Round (s) | Observation Clé |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FedAvg** | **0.5211** | **0.4216** | 0.6821 | 0.5399 | 2150.0 | 71.67 | Meilleur compromis performance / rapidité |
| **FedAvgM** | 0.5060 | 0.3980 | **0.6920** | **0.5680** | 2620.4 | 87.35 | Meilleur AUC-PR, temps plus élevé (+22 %) |
| **FedNova** | 0.5200 | 0.4210 | 0.6820 | 0.5390 | 2156.1 | 71.87 | Très proche de FedAvg |
| **FedMA** | 0.5200 | 0.4210 | 0.6820 | 0.5390 | 2517.0 | 83.90 | Performances proches de FedAvg, coût supérieur |
| **FedProx** | 0.4860 | 0.3810 | 0.6760 | 0.4690 | **2081.4** | **69.38** | Rapide, mais régularisation qui freine la précision |
| **FedProx+FedNova** | 0.4860 | 0.3810 | 0.6760 | 0.4690 | 2410.1 | 80.34 | Proche de FedProx |
| **SCAFFOLD** | 0.3400 | 0.2780 | 0.4390 | 0.3340 | 2556.1 | 85.20 | Plus faible sur ce jeu très déséquilibré |

| Performances Finales (Global) | Temps d'Entraînement (Global) |
| :---: | :---: |
| ![Performances Finales](results/aggregations/plots/final_performance_bars.png) | ![Temps d'Entraînement](results/aggregations/plots/training_time_comparison.png) |

![Courbes de Convergence](results/aggregations/plots/convergence_f1_aucpr.png)

### 3.2. Comparaison avec l'adaptation `test_17k.csv` (`Exp_Test_17k/results/aggregations/`)

Sur `test_17k.csv`, les métriques sont globalement plus élevées et l'évaluation est beaucoup plus rapide sur les méthodes standard :
- **FedAvg (`test_17k`)** : termine en **108.06 s** (~**3.60 s / round**) avec **F1 = 0.7516**, **Precision = 0.9370**, **Recall = 0.6275** et **AUC-PR = 0.8618** (`tp = 1056`, `fp = 71`, `tn = 15246`, `fn = 627`), avec des rappels de **0.8200** (Type 1), **0.9465** (Type 2) et **0.1159** (Type 3).
- **FedAvgM (`test_17k`)** : atteint **F1 = 0.7921**, **Precision = 0.9456**, **Recall = 0.6815** et **AUC-PR = 0.9038** (~2,5s–3,2s / round).
- **SCAFFOLD (`test_17k`)** : atteint **F1 = 0.5526**, **Precision = 0.9030**, **Recall = 0.3981** et **AUC-PR = 0.7112** (~65s–81s / round en raison de la boucle d'optimisation personnalisée).

| Performances Finales (`test_17k`) | Temps d'Entraînement (`test_17k`) |
| :---: | :---: |
| ![Performances Finales 17k](Exp_Test_17k/results/aggregations/plots/final_performance_bars.png) | ![Temps d'Entraînement 17k](Exp_Test_17k/results/aggregations/plots/training_time_comparison.png) |

![Courbes de Convergence 17k](Exp_Test_17k/results/aggregations/plots/convergence_f1_aucpr.png)

---

## 4. Sécurité : Attaques × Défenses (16 Scénarios)

Les expériences de sécurité croisent **4 attaques** (`none`, `data_poisoning` à 50 %, `backdoor` à 30 % avec trigger, `model_poisoning` avec `scale = -5.0`) et **4 défenses** (`none`, `gradient_clipping` avec `max_norm = 2.0`, `krum`, `median`) avec **1 client malveillant sur 3**.

### 4.1. Résultats sur le jeu de test global (`results/security/`)

| Attaque | Défense | F1-Score | Recall | Precision | AUC-PR | Backdoor ASR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `none` | `none` | 0.2114 | 0.4648 | 0.1368 | 0.1975 | — |
| `none` | `gradient_clipping` | 0.0214 | 0.2960 | 0.0111 | 0.0151 | — |
| `none` | `krum` | **0.2986** | 0.4695 | **0.2190** | **0.2378** | — |
| `none` | `median` | 0.1686 | **0.4988** | 0.1015 | 0.2019 | — |
| `data_poisoning` | `none` | 0.2232 | 0.4564 | 0.1477 | 0.1267 | — |
| `data_poisoning` | `gradient_clipping` | 0.0213 | 0.2956 | 0.0110 | 0.0154 | — |
| `data_poisoning` | `krum` | **0.2803** | 0.4713 | **0.1995** | 0.1245 | — |
| `data_poisoning` | `median` | 0.2380 | 0.4494 | 0.1619 | 0.0881 | — |
| `backdoor` | `none` | 0.2244 | 0.4587 | 0.1486 | 0.1356 | 1.0000 |
| `backdoor` | `gradient_clipping` | 0.0211 | 0.2937 | 0.0109 | 0.0150 | **0.9660** |
| `backdoor` | `krum` | **0.2786** | 0.4732 | **0.1974** | 0.1565 | 1.0000 |
| `backdoor` | `median` | 0.2382 | 0.4653 | 0.1601 | **0.2206** | 1.0000 |
| `model_poisoning` | `none` | 0.0000 | 0.0000 | 0.0000 | 0.0039 | — |
| `model_poisoning` | `gradient_clipping` | 0.0444 | 0.1776 | 0.0254 | 0.0177 | — |
| `model_poisoning` | `krum` | **0.2695** | **0.4811** | **0.1872** | **0.1837** | — |
| `model_poisoning` | `median` | 0.0000 | 0.0000 | 0.0000 | 0.1205 | — |

| Heatmap F1 (Global) | Heatmap AUC-PR (Global) |
| :---: | :---: |
| ![Heatmap F1](results/security/plots/heatmap_f1.png) | ![Heatmap AUC-PR](results/security/plots/heatmap_auc_pr.png) |

![Backdoor ASR](results/security/plots/backdoor_asr_by_defense.png)

### 4.2. Résultats et comparaison sur `test_17k.csv` (`Exp_Test_17k/results/security/`)

| Attaque | Défense | F1-Score | Recall | AUC-PR | Backdoor ASR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `none` | `none` | 0.7365 | 0.6055 | 0.8461 | — |
| `none` | `gradient_clipping` | **0.7663** | **0.6488** | 0.8217 | — |
| `none` | `krum` | 0.7447 | 0.6221 | 0.7504 | — |
| `none` | `median` | 0.7618 | 0.6441 | 0.8151 | — |
| `data_poisoning` | `none` | 0.5867 | 0.4242 | 0.8391 | — |
| `data_poisoning` | `gradient_clipping` | 0.5141 | 0.3512 | 0.8212 | — |
| `data_poisoning` | `krum` | 0.3905 | 0.2448 | 0.7458 | — |
| `data_poisoning` | `median` | **0.6150** | **0.4593** | 0.7986 | — |
| `backdoor` | `none` | 0.7308 | 0.5960 | **0.8580** | 1.0000 |
| `backdoor` | `gradient_clipping` | 0.7160 | 0.5811 | 0.7903 | **0.9964** |
| `backdoor` | `krum` | 0.7195 | 0.5829 | 0.7494 | 1.0000 |
| `backdoor` | `median` | **0.7621** | **0.6435** | 0.7996 | 0.9976 |
| `model_poisoning` | `none` | 0.0000 | 0.0000 | 0.0990 | — |
| `model_poisoning` | `gradient_clipping` | 0.2234 | 0.1408 | 0.2656 | — |
| `model_poisoning` | `krum` | **0.5739** | **0.4189** | **0.6108** | — |
| `model_poisoning` | `median` | 0.2755 | 0.1794 | 0.2760 | — |

| Heatmap F1 (`test_17k`) | Heatmap AUC-PR (`test_17k`) |
| :---: | :---: |
| ![Heatmap F1 17k](Exp_Test_17k/results/security/plots/heatmap_f1.png) | ![Heatmap AUC-PR 17k](Exp_Test_17k/results/security/plots/heatmap_auc_pr.png) |

![Backdoor ASR 17k](Exp_Test_17k/results/security/plots/backdoor_asr_by_defense.png)

**Ce qu'on retient sur la sécurité dans les deux régimes :**
- `model_poisoning` sans défense fait chuter le F1 à `0.0000`, et **`krum` reste la défense la plus efficace** contre l'empoisonnement de modèle (`F1 = 0.5739` sur `test_17k.csv`, `0.2695` sur le test global).
- Les attaques **backdoor** conservent un taux de succès (`ASR`) très élevé (`0.9964` à `1.0000` sur `test_17k.csv`), même lorsque les métriques globales sur les transactions non déclenchées restent élevées.

---

## 5. Reproduction

```bash
pip install -r requirements.txt

# Étude principale (test global)
python -m experiments.run_aggregations
python -m experiments.plot_aggregations
python -m experiments.run_security
python -m experiments.plot_security

# Adaptation Exp_Test_17k (test équilibré 17k)
python -m Exp_Test_17k.scripts.make_test_17k
python -m Exp_Test_17k.scripts.run_aggregations_17k
python -m Exp_Test_17k.scripts.plot_confusion_matrices_17k
python -m Exp_Test_17k.scripts.run_security_17k
```
