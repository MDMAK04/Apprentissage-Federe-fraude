# Détection de fraude bancaire par apprentissage fédéré : comparaison d'agrégations et évaluation sous attaques et défenses.

Ce projet présente une étude expérimentale complète de **l'apprentissage fédéré horizontal (Horizontal Federated Learning)** appliqué à la détection de transactions bancaires frauduleuses sur des données partitionnées de manière **Non-IID** entre **3 clients** (`client_1.csv`, `client_2.csv`, `client_3.csv`).

Au-delà de l'évaluation initiale sur le jeu de test global complet (`test_global.csv`), nous avons introduit un cadre d'expérimentation isolé (**`Exp_Test_17k/`**) reposant sur un jeu de test équilibré de **17 000 transactions** (`test_17k.csv`, contenant **15 317 transactions normales** et **561 fraudes par type `1`, `2` et `3`**, soit **1 683 fraudes** au total). Cela permet d'expliquer clairement chaque choix méthodologique et de comparer rigoureusement les performances, la vitesse d'exécution, le rappel par typologie de fraude et la résilience face aux attaques entre les deux régimes d'évaluation.

---

## 1. Architecture du Projet (Incluant `Exp_Test_17k/`)

```text
Project/
├── Exp_Test_17k/                   # Cadre expérimental isolé sur le jeu de test équilibré 17k
│   ├── data_processed/
│   │   └── test_17k.csv            # 17 000 lignes (15 317 normales + 561 par fraud_type 1, 2, 3)
│   ├── results/
│   │   ├── aggregations/           # Résultats 7 algorithmes sur test_17k.csv + plots/ + matrices de confusion
│   │   └── security/               # Résultats 16 scénarios sur test_17k.csv + security_summary.json + plots/
│   └── scripts/
│       ├── make_test_17k.py        # Échantillonnage stratifié équilibré des fraudes types 1, 2 et 3
│       ├── run_aggregations_17k.py # Entraînement des 7 agrégations + chronométrage + génération des plots
│       ├── run_security_17k.py     # Exécution des 16 scénarios (4 attaques × 4 défenses) + plots
│       └── plot_confusion_matrices_17k.py # Génération de confusion_matrix.png par méthode
├── data/
│   └── processed/                  # Données prétraitées Non-IID (client_1..3 + test_global.csv)
├── experiments/
│   ├── run_aggregations.py         # Benchmark initial des 7 algorithmes d'agrégation (30 rounds)
│   ├── plot_aggregations.py        # Courbes de convergence et comparatifs de temps (régime initial)
│   ├── run_security.py             # Matrice initiale 4 Attaques × 4 Défenses (16 scénarios)
│   └── plot_security.py            # Heatmaps (F1, AUC-PR) et Backdoor ASR (régime initial)
├── notebooks/
│   └── Fraud_dataset.ipynb         # Exploration (EDA), ingénierie des variables et partitionnement Non-IID
├── results/
│   ├── eda_*.png                   # Visualisations exploratoires des motifs de fraude
│   ├── aggregations/               # Résultats du benchmark initial
│   └── security/                   # Résultats des 16 scénarios initiaux
├── src/
│   ├── model.py                    # Architecture MLP et manipulation des poids aplatis
│   ├── aggregations.py             # Implémentation des 7 stratégies d'agrégation
│   ├── attacks.py                  # Data Poisoning, Backdoor Trigger et Model Poisoning
│   ├── defenses.py                 # Gradient Clipping, Krum et Coordinate-wise Median
│   ├── data_prep.py                # Prétraitement et création des partitions
│   └── evaluate.py                 # Calcul des métriques d'évaluation
└── requirements.txt
```

---

## 2. Choix Méthodologiques, Création de `test_17k.csv` et Explications Techniques

### 2.1. Pourquoi créer `Exp_Test_17k/` et `test_17k.csv` ?
1. **Équilibrage des 3 types de fraude (`fraud_type` 1, 2 et 3)** : Sur le jeu de test complet d'origine, les typologies de fraude ne sont pas représentées à parité, ce qui peut masquer les écarts de détection sur un type de fraude particulier (`recall_type_1`, `recall_type_2`, `recall_type_3`). `make_test_17k.py` sélectionne un quota égal par type de fraude (plafonné au minimum disponible sans remise : **561 lignes pour `fraud_type == 1`, 561 pour `fraud_type == 2` et 561 pour `fraud_type == 3`**, soit **1 683 fraudes**), puis complète avec **15 317 transactions normales (`fraud_type == 0`)** pour atteindre **17 000 lignes** mélangées (`seed = 42`).
2. **Isolation complète des expériences** : Tous les scripts et résultats de la nouvelle campagne sont placés dans `Exp_Test_17k/` afin de préserver intact l'historique et les résultats du test complet dans `results/`.
3. **Cohérence méthodologique** : Les mêmes partitions clients (`client_1.csv` à `client_3.csv`), la même architecture `Fraud MLP`, le même protocole (`30 rounds`, `3 époques locales`, seuil $\tau = 0.5$) et les mêmes fonctions de `src/aggregations.py`, `src/attacks.py` et `src/defenses.py` sont utilisés afin que toute différence provienne bien du protocole d'évaluation sur `test_17k.csv`.

### 2.2. Analyse Exploratoire (EDA)
Les analyses exploratoires ont mis en évidence des signatures comportementales fortes sur les montants, les catégories marchandes et la temporalité (heures et jours de la semaine) :

| Distribution des montants (`Amt`) | Fraudes par heure de la journée |
| :---: | :---: |
| ![EDA Montants](results/eda_amt_kde.png) | ![EDA Heures](results/eda_fraud_by_hour.png) |

| Fraudes par jour de la semaine | Détail par catégorie marchande |
| :---: | :---: |
| ![EDA Jours](results/eda_fraud_by_dayofweek.png) | ![EDA Catégories](results/eda_categories_detail.png) |

### 2.3. Explication des Choix et Ajustements Techniques Effectués
* **Métriques adaptées au déséquilibre** : L'*Accuracy* reste élevée du fait des nombreuses transactions légitimes (`15 317` normales sur `17 000` dans `test_17k.csv`), mais l'**AUC-PR**, le **F1-score**, le **Recall**, la **Precision** et les rappels par type de fraude (`recall_type_1`, `recall_type_2`, `recall_type_3`) donnent une lecture beaucoup plus fidèle de la détection de fraude.
* **Alignement des appels d'agrégation (`run_aggregations_17k.py`)** : Les méthodes d'agrégation et d'optimisation locale sont appelées avec leurs signatures exactes de `src/aggregations.py` (`fedavg`, `train_client_fedprox`, `fednova`, `fedprox_fednova`, `fedma`, `fedavgm`, `init_scaffold_controls`, `train_client_scaffold`, `scaffold_aggregate`), avec mesure du temps par *round* (`round_time_sec`) et du temps total (`training_time_sec`).
* **Boucles `GradientTape` (`fedprox`, `scaffold`) vs `model.fit` (`fedavg`, `fednova`, `fedma`, `fedavgm`)** : Les méthodes nécessitant un terme proximal explicite ($\frac{\mu}{2}\|w - w_{\text{global}}\|^2$) ou une correction de dérive par variables de contrôle (`c_local`, `c_global`) exécutent des pas d'optimisation personnalisés plus coûteux sur CPU (~65s–80s par *round* observés sur `scaffold` et `fedprox`), là où `fedavg` et `fedavgm` tournent en ~2,5s–5s par *round* sur `test_17k.csv`.
* **Matrices de confusion post-entraînement (`plot_confusion_matrices_17k.py`)** : Comme `tp`, `fp`, `tn` et `fn` sont enregistrés dans `metrics.json` (par exemple pour `fedavg` sur `test_17k.csv` : `tp = 1056`, `fp = 71`, `tn = 15246`, `fn = 627`), un script dédié génère `confusion_matrix.png` dans le dossier de chaque méthode (`Exp_Test_17k/results/aggregations/<methode>/confusion_matrix.png`) sans avoir à relancer l'entraînement.
* **Garde-fous numériques et `Backdoor ASR`** : Les probabilités prédites sont assainies (`np.nan_to_num`) pour éviter tout plantage en cas de divergence sous attaque forte, et le taux de succès du backdoor (`backdoor_asr`) mesure la proportion de fraudes déclenchées (`apply_backdoor_trigger`) prédites comme non-fraude (`prob < 0.5`).

---

## 3. Étude Comparative des 7 Algorithmes d'Agrégation (`test_17k.csv` vs Test Complet)

### 3.1. Résultats Observés sur `test_17k.csv` (30 Rounds, 3 Époques/Client)
Sur `test_17k.csv`, les scores de détection sont sensiblement plus élevés que sur le jeu de test complet initial :
* **`fedavg`** : termine en **108.06 s** (~**3.60 s / round** en moyenne) avec **F1 = 0.7516**, **Recall = 0.6275**, **Precision = 0.9370**, **Accuracy = 0.9589**, **AUC-ROC = 0.9710** et **AUC-PR = 0.8618**, avec un rappel fort sur le **Type 1 (`0.8200`)** et le **Type 2 (`0.9465`)**, et plus faible sur le **Type 3 (`0.1159`)**.
* **`fedavgm`** : atteint **F1 = 0.7921**, **Recall = 0.6815**, **Precision = 0.9456** et **AUC-PR = 0.9038** au Round 30 avec des temps rapides par *round* (~2,5s–3,2s).
* **`scaffold`** : atteint **F1 = 0.5526**, **Recall = 0.3981**, **Precision = 0.9030** et **AUC-PR = 0.7112** au Round 30 (~65s–81s par *round*).
* Les autres méthodes (`fedprox`, `fednova`, `fedprox_fednova`, `fedma`) sont également enregistrées dans `Exp_Test_17k/results/aggregations/` ainsi que dans `summary_comparison.json` et `Exp_Test_17k/results/aggregations/plots/comparison_table.csv`.

### 3.2. Comparaison Globale : Test Complet (`results/`) vs `test_17k.csv` (`Exp_Test_17k/`)

| Critère / Régime | Test Complet (`results/aggregations/`) | Test Équilibré 17k (`Exp_Test_17k/results/aggregations/`) | Ce que la Comparaison Montre |
| :--- | :--- | :--- | :--- |
| **Composition du test** | Jeu global complet (~555 719 lignes, ~0,39 % de fraudes) | 17 000 lignes (15 317 normales + 561 par fraude type 1, 2, 3) | Évaluation plus rapide et équitable entre les 3 types de fraude |
| **Ordre de grandeur des scores (ex. FedAvg)** | F1 ≈ `0.5211`, Precision ≈ `0.4216`, Recall ≈ `0.6821`, AUC-PR ≈ `0.5399` | F1 = `0.7516`, Precision = `0.9370`, Recall = `0.6275`, AUC-PR = `0.8618` | Meilleure précision et meilleur F1/AUC-PR sur le sous-ensemble 17k |
| **Rappel par type de fraude (FedAvg)** | Type 1 ≈ `0.8169`, Type 2 ≈ `0.9459`, Type 3 ≈ `0.1141` | Type 1 = `0.8200`, Type 2 = `0.9465`, Type 3 = `0.1159` | Le Type 3 reste le plus difficile à détecter dans les deux cas |
| **Vitesse d'exécution** | ~2 081 s à 2 620 s selon la méthode (~69s–87s / round) | `fedavg` en `108.06 s` (~3.60s / round) ; `scaffold` ~65s–81s / round | Gain de temps majeur sur les méthodes standard grâce à la taille de test réduite |

### 3.3. Visualisations des Agrégations (`test_17k.csv`)

| Comparaison des Performances Finales (`test_17k`) | Comparaison des Temps d'Entraînement (`test_17k`) |
| :---: | :---: |
| ![Performances Finales 17k](Exp_Test_17k/results/aggregations/plots/final_performance_bars.png) | ![Temps d'Entraînement 17k](Exp_Test_17k/results/aggregations/plots/training_time_comparison.png) |

![Courbes de Convergence 17k](Exp_Test_17k/results/aggregations/plots/convergence_f1_aucpr.png)

*(Les matrices de confusion par méthode se trouvent dans `Exp_Test_17k/results/aggregations/<methode>/confusion_matrix.png`, et le tableau détaillé dans `Exp_Test_17k/results/aggregations/plots/comparison_table.csv`).*

---

## 4. Évaluation de la Sécurité : Attaques × Défenses (`test_17k.csv` vs Test Complet)

Les **16 scénarios** (`4 attaques × 4 défenses`, avec `1 client malveillant` sur `3`, `poison_rate = 0.5` pour `data_poisoning`, `poison_rate = 0.3` pour `backdoor`, `scale = -5.0` pour `model_poisoning`, `clip_max_norm = 2.0`) ont été exécutés sur `test_17k.csv` dans `Exp_Test_17k/scripts/run_security_17k.py`.

### 4.1. Résultats des 16 Scénarios sur `test_17k.csv`

| Attaque | Défense | F1-Score | Recall | AUC-PR | Backdoor ASR | Durée (s) | Lecture Rapide (`test_17k.csv`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `none` | `none` | 0.7365 | 0.6055 | 0.8461 | — | 61.00 | Référence saine sans défense |
| `none` | `gradient_clipping` | **0.7663** | **0.6488** | 0.8217 | — | 58.75 | Très bon F1 et Recall sur `test_17k.csv` |
| `none` | `krum` | 0.7447 | 0.6221 | 0.7504 | — | 58.27 | Stable en environnement sain |
| `none` | `median` | 0.7618 | 0.6441 | 0.8151 | — | 59.05 | Maintient un haut niveau de performance |
| `data_poisoning` | `none` | 0.5867 | 0.4242 | 0.8391 | — | 62.45 | F1 et Recall nettement réduits sans défense |
| `data_poisoning` | `gradient_clipping` | 0.5141 | 0.3512 | 0.8212 | — | 58.56 | Protection partielle |
| `data_poisoning` | `krum` | 0.3905 | 0.2448 | 0.7458 | — | 62.10 | F1 plus bas sous empoisonnement de données |
| `data_poisoning` | `median` | **0.6150** | **0.4593** | 0.7986 | — | 58.35 | Meilleur F1 et Recall face au data poisoning |
| `backdoor` | `none` | 0.7308 | 0.5960 | **0.8580** | 1.0000 | 62.60 | Détection globale préservée, trigger à 100 % |
| `backdoor` | `gradient_clipping` | 0.7160 | 0.5811 | 0.7903 | **0.9964** | 95.98 | ASR quasi maximal (`0.9964`) |
| `backdoor` | `krum` | 0.7195 | 0.5829 | 0.7494 | 1.0000 | 62.26 | ASR à `1.0000` |
| `backdoor` | `median` | **0.7621** | **0.6435** | 0.7996 | 0.9976 | 61.98 | Meilleur F1 global sous backdoor, ASR ~`0.9976` |
| `model_poisoning` | `none` | 0.0000 | 0.0000 | 0.0990 | — | 59.34 | Effondrement total sans défense |
| `model_poisoning` | `gradient_clipping` | 0.2234 | 0.1408 | 0.2656 | — | 60.64 | Récupération limitée |
| `model_poisoning` | `krum` | **0.5739** | **0.4189** | **0.6108** | — | 62.22 | **Meilleure défense** contre l'empoisonnement de modèle |
| `model_poisoning` | `median` | 0.2755 | 0.1794 | 0.2760 | — | 60.73 | Résistance modérée |

*(Tableau complet et détails dans `Exp_Test_17k/results/security/security_summary.json` et `Exp_Test_17k/results/security/plots/security_comparison_table.csv`).*

### 4.2. Comparaison Sécurité : Test Complet (`results/security/`) vs `test_17k.csv` (`Exp_Test_17k/results/security/`)
* **Scores globaux plus élevés sur `test_17k.csv`** : Là où le F1 tournait autour de `0.02` à `0.30` sur le test complet, il atteint `0.7365` (`atk_none__def_none`) et monte jusqu'à `0.7663` (`atk_none__def_gradient_clipping`) ou `0.7621` (`atk_backdoor__def_median`) sur `test_17k.csv`.
* **Même diagnostic structurel sur les attaques** :
  * `model_poisoning` sans défense fait chuter le F1 à `0.0000` dans les deux régimes, et **`krum` reste la défense la plus efficace** pour contrer l'attaque de modèle (`F1 = 0.5739` et `AUC-PR = 0.6108` sur `test_17k.csv`).
  * L'attaque **backdoor** reste très difficile à contrer par les défenses d'agrégation seules : l'**ASR reste proche de 1.0** (`0.9964` à `1.0000`) sur `test_17k.csv` comme sur le test complet (`0.9660` à `1.0000`), même lorsque la détection globale sur les données propres reste bonne.

### 4.3. Visualisations Croisées Sécurité (`test_17k.csv`)

| Matrice F1-Score (`test_17k`) | Matrice AUC-PR (`test_17k`) |
| :---: | :---: |
| ![Heatmap F1 17k](Exp_Test_17k/results/security/plots/heatmap_f1.png) | ![Heatmap AUC-PR 17k](Exp_Test_17k/results/security/plots/heatmap_auc_pr.png) |

![Backdoor ASR 17k](Exp_Test_17k/results/security/plots/backdoor_asr_by_defense.png)

---

## 5. Reproduction des Expériences

```bash
# 1. Installation des dépendances
pip install -r requirements.txt

# 2. Génération du jeu de test équilibré 17k (si non déjà présent)
python -m Exp_Test_17k.scripts.make_test_17k

# 3. Campagne d'agrégation sur test_17k.csv + plots + matrices de confusion
python -m Exp_Test_17k.scripts.run_aggregations_17k
python -m Exp_Test_17k.scripts.plot_confusion_matrices_17k

# 4. Campagne sécurité (16 scénarios) sur test_17k.csv + plots
python -m Exp_Test_17k.scripts.run_security_17k

# 5. (Optionnel) Campagnes d'origine sur le jeu de test complet
python -m experiments.run_aggregations
python -m experiments.plot_aggregations
python -m experiments.run_security
python -m experiments.plot_security
```