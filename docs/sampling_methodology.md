# Méthodologie d'échantillonnage et de partitionnement Non-IID (HFL)

## 1. Contexte et problématique initiale
Le jeu de données original **Credit Card Fraud Detection** (`fraudTrain.csv` et `fraudTest.csv`, 23 colonnes, 14 catégories) présente deux caractéristiques majeures qui influencent la conception de notre architecture d'Apprentissage Fédéré Horizontal (**HFL**) :

1. **Déséquilibre extrême des classes (*Class Imbalance*)** : dans `fraudTrain.csv` ($1\,296\,675$ transactions), seules $7\,506$ transactions sont frauduleuses (`is_fraud = 1`), soit un taux d'environ $0.579\%$.
2. **Hétérogénéité des types de fraude (*Non-IID across clients*)** : afin de simuler une spécialisation locale des clients (3 clients fédérés), chaque client reçoit des transactions normales (`is_fraud = 0`) et un seul groupe de fraudes défini à partir de la variable `category` :
   - **Type 1 (POS / Magasin)** : `grocery_pos`, `shopping_pos`, `misc_pos` ($2\,836$ fraudes dans *Train*).
   - **Type 2 (Net / En ligne)** : `shopping_net`, `misc_net`, `grocery_net` ($2\,762$ fraudes dans *Train*).
   - **Type 3 (Mobilité, services & divers)** : `gas_transport`, `travel`, `entertainment`, `kids_pets`, `home`, `food_dining`, `personal_care`, `health_fitness` ($1\,908$ fraudes dans *Train*).

---

## 2. Justification de la réduction du volume d'exemples (*Subsampling*)

Réduire le nombre d'exemples par rapport au jeu de données brut est un choix méthodologique délibéré et nécessaire pour plusieurs raisons :

### 2.1 Éviter la domination d'un client par le volume de fraudes
Les trois groupes de fraudes ne disposent pas du même nombre d'occurrences naturelles dans `fraudTrain.csv` ($2\,836$, $2\,762$ et $1\,908$). En fixant un plafond identique de **$N_{\text{fraud}} = 1\,800$ fraudes par client** (borne supérieure dictée par le Type 3 qui compte $1\,908$ cas), on garantit :
- Une contribution équitable en exemples positifs lors des mises à jour locales.
- Qu'aucun client ne domine l'agrégation globale simplement parce que son type de fraude est plus fréquent dans les données brutes.

### 2.2 Améliorer la qualité de l'apprentissage malgré le déséquilibre
Conserver l'intégralité des $1\,289\,169$ transactions normales face à $1\,800$ fraudes par client créerait un ratio extrêmement défavorable ($0.14\%$ de positifs par partition locale), rendant l'optimisation locale lente et instable sur de nombreux *rounds* fédérés.
En sélectionnant **$N_{\text{normal}} = 12\,000$ transactions normales par client**, chaque partition locale contient :

$$N_{\text{client}} = N_{\text{normal}} + N_{\text{fraud}} = 12\,000 + 1\,800 = 13\,800 \text{ lignes}$$

Soit une proportion de fraude locale de :

$$p_{\text{fraud, local}} = \frac{1\,800}{13\,800} \approx 13.04\%$$

Ce ratio reste minoritaire (le comportement normal demeure dominant) tout en offrant un signal positif suffisant pour que chaque client apprenne efficacement les caractéristiques de son type de fraude.

### 2.3 Efficacité computationnelle en simulation fédérée
L'entraînement fédéré nécessite plusieurs *rounds* de communication et d'entraînement local sur plusieurs algorithmes d'agrégation (**FedAvg**, **FedProx**, **FedNova**, **FedMA**, **Hybride FedProx+FedNova**) ainsi que des scénarios d'attaque et de défense. Travailler sur des partitions calibrées ($3 \times 13\,800 = 41\,400$ lignes d'entraînement au total) permet d'itérer rapidement, de contrôler la reproductibilité (`random_state` fixe) et de consacrer les ressources de calcul aux comparaisons expérimentales.

### 2.4 Constitution d'un jeu de test global représentatif et équilibré
Le fichier `data/processed/test_global.csv` est construit à partir de `fraudTest.csv` en combinant des transactions normales (`is_fraud = 0`) et des fraudes issues des **trois types** (`is_fraud = 1`, par exemple $600$ fraudes par type soit $1\,800$ fraudes + $15\,000$ transactions normales). Cela permet :
- D'évaluer le modèle global sur des fraudes qu'aucun client n'a vues dans les autres groupes lors de son entraînement local.
- De maintenir un temps d'évaluation constant et rapide à la fin de chaque *round* fédéré.

---

## 3. Synthèse des fichiers générés dans `data/processed/`
- `data/processed/client_1.csv` : $12\,000$ normales + $1\,800$ fraudes Type 1 (POS / Magasin).
- `data/processed/client_2.csv` : $12\,000$ normales + $1\,800$ fraudes Type 2 (Net / En ligne).
- `data/processed/client_3.csv` : $12\,000$ normales + $1\,800$ fraudes Type 3 (Mobilité, services & divers).
- `data/processed/test_global.csv` : transactions normales + fraudes des Types 1, 2 et 3 issues de `fraudTest.csv`.