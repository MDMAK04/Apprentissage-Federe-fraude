# Détection de Fraude Bancaire par Apprentissage Fédéré Horizontal (FL) : Performance, Convergence et Robustesse Adversariale

Ce projet présente une étude expérimentale complète de **l'apprentissage fédéré horizontal (Horizontal Federated Learning)** appliqué à la détection de transactions bancaires frauduleuses. L'objectif est d'évaluer le compromis entre **confidentialité des données**, **qualité de détection sur données fortement déséquilibrées et Non-IID**, **temps de convergence**, et **résilience face aux attaques byzantines et d'empoisonnement**.

---

## 1. Architecture du Projet

```text
Project/
├── data/
│   └── processed/                  # Données prétraitées partitionnées (Non-IID : client_1..3 + test_global.csv)
├── experiments/
│   ├── run_aggregations.py         # Benchmark des 7 algorithmes d'agrégation (30 rounds)
│   ├── plot_aggregations.py        # Génération des courbes de convergence et comparatifs de temps
│   ├── run_security.py             # Matrice expérimentale 4 Attaques × 4 Défenses (16 scénarios)
│   └── plot_security.py            # Génération des heatmaps (F1, AUC-PR) et graphiques Backdoor ASR
├── notebooks/
│   └── Fraud_dataset.ipynb         # Exploration (EDA), ingénierie des variables et partitionnement Non-IID
├── results/
│   ├── eda_*.png                   # Visualisations exploratoires des motifs de fraude
│   ├── aggregations/               # Métriques JSON, historiques CSV, matrices de confusion et plots
│   └── security/                   # Résultats des 16 scénarios, security_summary.json et plots/
├── src/
│   ├── model.py                    # Architecture MLP et manipulation des poids aplatis
│   ├── aggregations.py             # Implémentation des 7 stratégies d'agrégation
│   ├── attacks.py                  # Data Poisoning, Backdoor Trigger et Model Poisoning
│   └── defenses.py                 # Gradient Clipping, Krum et Coordinate-wise Median
└── requirements.txt
```

---

## 2. Problématique des Données et Choix Méthodologiques (De A à Z)

### 2.1. Défis liés au jeu de données
1. **Déséquilibre extrême des classes** : Sur le jeu de test global (`test_global.csv`, ~555 719 transactions), les fraudes ne représentent qu'environ **0,39 %** (`2 145` fraudes contre `553 574` transactions légitimes).
   * *Conséquence métrique* : L'**Accuracy** (~99,5 %) est trompeuse. Nous privilégions l'**AUC-PR** (aire sous la courbe Précision-Rappel), le **F1-score**, le **Recall** et la **Precision**.
2. **Hétérogénéité statistique (Non-IID)** : Les données sont réparties entre **3 clients** aux profils transactionnels distincts afin de simuler trois institutions bancaires ne partageant jamais leurs données brutes.
3. **Typologies multiples de fraude (`fraud_type`)** : Le dataset comporte plusieurs mécanismes de fraude distincts (`Type 1`, `Type 2`, `Type 3`), nécessitant un suivi granulaire du rappel par type de fraude.

### 2.2. Analyse Exploratoire (EDA)
Les analyses exploratoires ont mis en évidence des signatures comportementales fortes sur les montants, les catégories marchandes et la temporalité (heures et jours de la semaine) :

| Distribution des montants (`Amt`) | Fraudes par heure de la journée |
| :---: | :---: |
| ![EDA Montants](results/eda_amt_kde.png) | ![EDA Heures](results/eda_fraud_by_hour.png) |

| Fraudes par jour de la semaine | Détail par catégorie marchande |
| :---: | :---: |
| ![EDA Jours](results/eda_fraud_by_dayofweek.png) | ![EDA Catégories](results/eda_categories_detail.png) |

### 2.3. Pourquoi ces choix techniques ?
* **Modèle neuronal léger (`Fraud MLP`)** : Choisi pour sa capacité à modéliser des frontières non linéaires sur des données tabulaires volumineuses tout en limitant le coût de communication et le temps d'agrégation CPU par round.
* **Protocole d'entraînement** : `30 rounds` de communication globale avec `3 époques locales` par client (`batch_size = 256`, seuil de décision fixe $\tau = 0.5$) pour observer à la fois la vitesse de convergence et la dérive des clients (*client drift*).
* **Stabilité numérique** : Ajout de garde-fous (`np.isfinite` / `np.nan_to_num`) lors de l'évaluation pour capturer proprement les divergences numériques induites par des attaques agressives sans interrompre les campagnes expérimentales.

---

## 3. Étude Comparative des 7 Algorithmes d'Agrégation

Nous avons évalué 7 méthodes d'agrégation fédérée sur 30 rounds en environnement Non-IID : **FedAvg**, **FedProx**, **FedNova**, **FedProx + FedNova**, **FedMA**, **FedAvgM** et **SCAFFOLD**.

### 3.1. Tableau Récapitulatif des Performances et Temps de Calcul

| Algorithme | F1-Score | Precision | Recall | AUC-PR | Temps Total (s) | Temps Moyen / Round (s) | Observation Clé |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FedAvg** | **0.5211** | **0.4216** | 0.6821 | 0.5399 | 2150.0 | 71.67 | **Meilleur compromis performance / rapidité** |
| **FedAvgM** | 0.5060 | 0.3980 | **0.6920** | **0.5680** | 2620.4 | 87.35 | Meilleur AUC-PR (+0.03), mais **+22 % de temps** |
| **FedNova** | 0.5200 | 0.4210 | 0.6820 | 0.5390 | 2156.1 | 71.87 | Quasi identique à FedAvg |
| **FedMA** | 0.5200 | 0.4210 | 0.6820 | 0.5390 | 2517.0 | 83.90 | Bon score mais surcoût d'alignement |
| **FedProx** | 0.4860 | 0.3810 | 0.6760 | 0.4690 | **2081.4** | **69.38** | Le plus rapide, mais régularisation trop forte |
| **FedProx+FedNova** | 0.4860 | 0.3810 | 0.6760 | 0.4690 | 2410.1 | 80.34 | Dominé par l'effet régularisateur de FedProx |
| **SCAFFOLD** | 0.3400 | 0.2780 | 0.4390 | 0.3340 | 2556.1 | 85.20 | Instable sur ces données très déséquilibrées |

*(Données détaillées disponibles dans `results/aggregations/summary_comparison.json` et les fichiers `history.csv` individuels).*

### 3.2. Analyse Visuelle : Convergence, Scores Finaux et Coût Temporel

| Comparaison des Performances Finales | Comparaison des Temps d'Entraînement |
| :---: | :---: |
| ![Performances Finales](results/aggregations/plots/final_performance_bars.png) | ![Temps d'Entraînement](results/aggregations/plots/training_time_comparison.png) |

![Courbes de Convergence](results/aggregations/plots/convergence_f1_aucpr.png)

### 3.3. Analyse Détaillée & Arbitrage FedAvg vs FedAvgM
1. **Analyse par type de fraude (cas FedAvg)** : Le modèle détecte très bien les fraudes de **Type 2 (`94.6 %`)** et de **Type 1 (`81.7 %`)**, mais peine sur le **Type 3 (`11.4 %`)**, plus rare et subtil.
2. **Pourquoi favoriser FedAvg face à FedAvgM ?**
   * Bien que **FedAvgM** obtienne le meilleur **AUC-PR (`0.57` vs `0.54`)**, ses scores de **F1 (`0.51` vs `0.52`)** et de **Recall (`0.69` vs `0.68`)** restent très proches de **FedAvg**.
   * En revanche, **FedAvgM** exige `2620.4 s` contre `2150.0 s` pour **FedAvg** (soit **~7,8 minutes supplémentaires** par campagne).
   * **Conclusion opérationnelle** : Dans un système nécessitant des réentraînements fréquents ou disposant de ressources CPU limitées, **FedAvg** offre le meilleur compromis global. **FedAvgM** est réservé aux entraînements hors ligne où l'on cherche à maximiser le classement probabiliste (`AUC-PR`).

---

## 4. Évaluation de la Sécurité : Impact des Attaques et Efficacité des Défenses

Pour tester la robustesse du système fédéré, **1 client sur 3 (`client_1`)** a été compromis selon 4 régimes d'attaque croisés avec 4 mécanismes de défense (**16 scénarios**).

### 4.1. Catalogue des Attaques et Défenses Testées
* **Attaques** :
  1. `none` : Environnement sain (référence).
  2. `data_poisoning` : Inversion/corruption des étiquettes sur 50 % des données du client malveillant.
  3. `backdoor` : Insertion d'un déclencheur (*trigger*) sur 30 % des transactions du client malveillant pour forcer la prédiction `non-fraude (0)`.
  4. `model_poisoning` : Inversion et amplification agressive du vecteur de mise à jour locale ($\text{scale} = -5.0$).
* **Défenses** :
  1. `none` : Agrégation standard pondérée sans filtrage.
  2. `gradient_clipping` : Écrêtage de la norme L2 des mises à jour ($\text{max\_norm} = 2.0$).
  3. `krum` : Sélection géométrique de la mise à jour la plus proche de ses voisins ($f = 1$ client byzantin).
  4. `median` : Agrégation robuste par médiane coordonnée par coordonnée.

### 4.2. Matrice Complète des Résultats (16 Scénarios)

| Attaque | Défense | F1-Score | Recall | Precision | AUC-PR | Backdoor ASR | Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `none` | `none` | 0.2114 | 0.4648 | 0.1368 | 0.1975 | — | Baseline sécurité |
| `none` | `gradient_clipping` | 0.0214 | 0.2960 | 0.0111 | 0.0151 | — | Clipping trop restrictif (bride l'apprentissage) |
| `none` | `krum` | **0.2986** | 0.4695 | **0.2190** | **0.2378** | — | Élimine le bruit Non-IID extrême |
| `none` | `median` | 0.1686 | **0.4988** | 0.1015 | 0.2019 | — | Préserve le classement (AUC-PR), précision faible |
| `data_poisoning` | `none` | 0.2232 | 0.4564 | 0.1477 | 0.1267 | — | Chute nette de l'AUC-PR (-36 %) |
| `data_poisoning` | `gradient_clipping` | 0.0213 | 0.2956 | 0.0110 | 0.0154 | — | Apprentissage paralysé par le seuil de norme |
| `data_poisoning` | `krum` | **0.2803** | 0.4713 | **0.1995** | 0.1245 | — | Meilleur F1 face à l'empoisonnement de données |
| `data_poisoning` | `median` | 0.2380 | 0.4494 | 0.1619 | 0.0881 | — | Résistance partielle sur le F1 |
| `backdoor` | `none` | 0.2244 | 0.4587 | 0.1486 | 0.1356 | 1.0000 | Porte dérobée 100 % active |
| `backdoor` | `gradient_clipping` | 0.0211 | 0.2937 | 0.0109 | 0.0150 | **0.9660** | Seule légère baisse d'ASR, mais modèle inutilisable |
| `backdoor` | `krum` | **0.2786** | 0.4732 | **0.1974** | 0.1565 | 1.0000 | Préserve la détection globale, mais pas contre le trigger |
| `backdoor` | `median` | 0.2382 | 0.4653 | 0.1601 | **0.2206** | 1.0000 | Meilleur AUC-PR global sous backdoor |
| `model_poisoning` | `none` | 0.0000 | 0.0000 | 0.0000 | 0.0039 | — | **Effondrement total** (divergence numérique `NaN`) |
| `model_poisoning` | `gradient_clipping` | 0.0444 | 0.1776 | 0.0254 | 0.0177 | — | Empêche le crash mais détection quasi nulle |
| `model_poisoning` | `krum` | **0.2695** | **0.4811** | **0.1872** | **0.1837** | — | **Seule défense efficace** contre l'attaque de modèle |
| `model_poisoning` | `median` | 0.0000 | 0.0000 | 0.0000 | 0.1205 | — | Décalage des scores sous le seuil 0.5 |

*(Table complète exportée dans `results/security/plots/security_comparison_table.csv`).*

### 4.3. Visualisations Croisées (Attaques × Défenses)

| Matrice F1-Score | Matrice AUC-PR |
| :---: | :---: |
| ![Heatmap F1](results/security/plots/heatmap_f1.png) | ![Heatmap AUC-PR](results/security/plots/heatmap_auc_pr.png) |

![Backdoor ASR](results/security/plots/backdoor_asr_by_defense.png)

### 4.4. Enseignements Clés sur la Sécurité
1. **Vulnérabilité critique au Model Poisoning** : Sans défense (`def_none`), une seule mise à jour inversée (`scale = -5.0`) détruit complètement le modèle global (`F1 = 0.0000`, `AUC-PR = 0.0039`).
2. **Supériorité de Krum** : `Krum` est la défense la plus robuste de cette étude. Non seulement elle rejette le client malveillant sous `model_poisoning` (`F1 = 0.2695`), mais elle améliore également le `F1` en environnement sain (`0.2986`) en filtrant les mises à jour clients trop éloignées dues à l'hétérogénéité Non-IID.
3. **Le piège du Gradient Clipping mal calibré** : Avec un seuil `max_norm = 2.0`, le clipping écrase les gradients légitimes nécessaires pour apprendre la classe minoritaire (`F1` bloqué autour de `0.02`), dégradant le modèle autant qu'une attaque.
4. **Furtivité des attaques Backdoor** : Les défenses statistiques d'agrégation (`Krum`, `Median`) préservent la performance globale sur les données propres (`F1` jusqu'à `0.2786`), mais **n'empêchent pas l'activation du déclencheur** (`ASR = 1.0000`), car les mises à jour backdoor conservent une norme et une direction proches des clients honnêtes.

---

## 5. Reproduction des Expériences

```bash
# 1. Installation des dépendances
pip install -r requirements.txt

# 2. Lancement du benchmark des 7 algorithmes d'agrégation
python -m experiments.run_aggregations
python -m experiments.plot_aggregations

# 3. Lancement de la matrice de sécurité (16 scénarios)
python -m experiments.run_security
python -m experiments.plot_security
```
