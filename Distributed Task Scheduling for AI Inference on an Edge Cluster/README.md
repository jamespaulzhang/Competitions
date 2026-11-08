# Ordonnancement distribué de tâches d'inférence IA sur un cluster edge
**Distributed Task Scheduling for AI Inference on an Edge Cluster**

> Compétition : [Huawei 2025 France Tech Arena](https://huawei.agorize.com/en/challenges/2025-france-tech-arena) — piste **Light Chaser** · Round 1 (en ligne)
> Langage : Python 3 (bibliothèque standard uniquement) · Limites : 30 s / 512 Mo

*English version: [README.en.md](README.en.md)*

---

## 1. Présentation du problème

Plusieurs utilisateurs soumettent des requêtes d'inférence IA à des instants différents. Le cluster comporte **N types de serveurs hétérogènes** : un serveur de type `i` possède `g_i` NPU, un coefficient de vitesse `k_i` et une mémoire `m_i` par NPU. Il faut construire, pour chaque utilisateur, un plan d'envoi : à quel instant, combien d'échantillons (batch) et vers quel NPU de quel serveur. L'objectif est que chaque utilisateur traite ses `cnt_i` échantillons dans sa fenêtre `[s_i, e_i)`.

Contraintes et mécanismes principaux :

| Élément | Règle |
|---|---|
| Temps d'inférence | un batch de taille `B` prend `⌈B / (k_i·√B)⌉` ms |
| Mémoire | `a_i × B + b_i ≤ m_serveur` (`a_i`, `b_i` : paramètres du modèle de l'utilisateur) |
| Latence réseau | utilisateur `j` → serveur de type `i` : `latency[i][j]` ms ; la requête suivante peut partir à `x + latency + 1` |
| File d'attente NPU | triée par heure d'arrivée (à égalité, par ID utilisateur) ; à chaque milliseconde, les ressources sont allouées dans l'ordre tant que la mémoire le permet |
| Format de sortie | `1 ≤ T_i ≤ 300` requêtes par utilisateur, instants strictement croissants, `time_1 ≥ s_i`, somme des batchs égale à `cnt_i` |

### Notation

```
Score = h(K) × Σ_i h((end_i − e_i)/(e_i − s_i)) × p(move_i) × q(i) × 10000

h(x) = 2^(−x/100)    # pénalité de retard (K = nombre d'utilisateurs en retard)
p(x) = 2^(−x/200)    # pénalité de migration (move_i = nombre de changements de NPU)
q(x) = 2^(−x/5000)   # poids de l'utilisateur (plus l'ID est petit, plus il compte)
```

L'objectif est donc de **finir tôt, éviter les retards et limiter les migrations**.

L'énoncé complet (chinois et anglais) se trouve dans le dossier `problem-statement/`.

---

## 2. Structure du dossier

```
Distributed Task Scheduling for AI Inference on an Edge Cluster/
├── lazy_event_scheduler_optimized.py   # Algorithme principal : ordonnanceur à événements paresseux (code soumis)
├── validator.py                        # Évaluateur local : simule les files et la mémoire des NPU, calcule le score
├── generate_big_input.py               # Générateur aléatoire de grandes instances de test
├── input.txt                           # Exemple d'entrée (exemple officiel)
├── output.txt                          # Exemple de sortie
└── problem-statement/
    ├── LightChaser - Problem round 1.pdf
    └── 边缘集群上用于AI推理的分布式任务调度.pdf
```

---

## 3. Approche : ordonnanceur à événements paresseux (Lazy Event Scheduler)

Il s'agit d'une **simulation gloutonne pilotée par événements**. Un tas min contient les « prochains envois possibles » de chaque utilisateur. À chaque itération, on extrait l'événement le plus urgent, on choisit la meilleure combinaison (serveur, NPU, batch), puis on programme l'événement suivant de cet utilisateur.

### 3.1 Priorité des événements
Chaque événement a pour priorité un triplet :

1. **Instant d'envoi** : le plus tôt passe en premier ;
2. **Fraction de fenêtre restante** `(e_i − t) / (e_i − s_i)` : le plus urgent passe en premier ;
3. **Volume** `cnt_i` : le plus gros passe en premier.

### 3.2 Choix du NPU (priorité à l'absence de migration)
1. **Affectation collante** : si l'utilisateur a déjà un NPU, on le réutilise en priorité, ce qui évite toute pénalité de migration ;
2. **Candidats Top-K** : sinon, pour chaque type de serveur, on prend les `K = 3` NPU les plus tôt disponibles dans un tas des temps de libération, sans parcourir tous les NPU.

### 3.3 Choix de la taille de batch
- La borne mémoire donne `B_max = min(échantillons restants, ⌊(m − b_i)/a_i⌋, 1000)` ;
- Candidats : `{B_max, B_max/2, B_max/4, B_max/8, B_max/16}` ;
- Pour chaque candidat, on estime l'**heure de fin projetée** (fin du batch courant + temps pour traiter le reste avec le batch maximal) et on garde la plus petite.

Comme le temps d'inférence vaut environ `√B / k`, un grand batch coûte moins cher par échantillon : l'algorithme privilégie naturellement le plus grand batch autorisé par la mémoire.

### 3.4 Attente et nouvelle tentative
Si aucune solution n'est possible à l'instant courant (par exemple mémoire insuffisante), l'événement est décalé d'1 ms et réinséré dans le tas.

### 3.5 Fusion en post-traitement
Les requêtes consécutives d'un même utilisateur vers le même NPU, espacées d'au plus `MERGE_MAX_GAP` (4 ms), sont fusionnées en une seule si la mémoire le permet. Cela réduit le nombre de requêtes.

### Complexité
Chaque événement n'examine que `N × K` candidats et un nombre constant de tailles de batch. Le coût total est d'environ `O(R · N · K · log G)` (`R` : nombre de requêtes, `G` : nombre total de NPU), très en dessous de la limite de 30 s.

### Paramètres réglables
En tête de `lazy_event_scheduler_optimized.py` :

| Paramètre | Valeur par défaut | Rôle |
|---|---|---|
| `MAX_B_LIMIT` | 1000 | Taille de batch maximale (contrainte de l'énoncé) |
| `TOP_K_NPU_PEEK` | 3 | Nombre de NPU les plus libres examinés par type de serveur |
| `MERGE_MAX_GAP` | 4 | Écart maximal (ms) pour la fusion en post-traitement |
| `DEADLINE_RATIO_SCALE` | 1.5 | Facteur d'échelle de la fraction de fenêtre (priorité des événements) |

---

## 4. Utilisation

Prérequis : Python 3.8+, aucune dépendance externe.

**Lancer l'ordonnanceur** (lit l'entrée standard, écrit sur la sortie standard) :

```bash
python3 lazy_event_scheduler_optimized.py < input.txt > output.txt
```

**Évaluer localement** :

```bash
python3 validator.py input.txt output.txt
# sans argument : exécute la démo intégrée
python3 validator.py
```

L'évaluateur vérifie la validité de la sortie (ordre des instants, indices de NPU, mémoire, total d'échantillons, etc.). Il simule ensuite milliseconde par milliseconde la file et la mémoire de chaque NPU. Il affiche le score total, le nombre `K` d'utilisateurs en retard, ainsi que l'heure de fin et le nombre de migrations de chaque utilisateur.

**Générer une grande instance de test** :

```bash
python3 generate_big_input.py   # par défaut N=8, M=200, seed=42
```

> ⚠️ Le générateur écrit par défaut dans `input.txt` et **écrase** l'exemple officiel. Pensez à modifier le paramètre `filename`.
> Certaines plages du générateur (`k ∈ [2,8]`, `m ∈ [8000,20000]`, instants jusqu'à 200 000 ms) dépassent les contraintes officielles : elles servent aux tests de charge.

---

## 5. Résultats des tests locaux

| Instance | Utilisateurs | Requêtes | Retards K | Migrations | Score | Temps d'exécution |
|---|---|---|---|---|---|---|
| Exemple officiel `input.txt` | 3 | 11 | 0 | 0 | 30 200,13 | < 0,1 s |
| `generate_big_input.py` (N=8, M=200, seed=42) | 200 | 801 | 0 | 0 | 1 986 095,35 | ≈ 0,04 s |

*Scores obtenus avec `validator.py` en local, et non avec l'évaluation officielle.*

---

## 6. Pistes d'amélioration

- Intégrer le poids utilisateur `q(i)` dans `make_event_priority`, pour favoriser les petits ID en cas de conflit ;
- Vérifier et borner explicitement le nombre de requêtes par utilisateur (`T_i ≤ 300`) ;
- Ajuster les paramètres (fusion, choix du batch…) par recherche sur grille sur plusieurs instances aléatoires ;
- Affiner la solution gloutonne par recherche locale ou recuit simulé.

---

## 7. Références

- Page de la compétition : <https://huawei.agorize.com/en/challenges/2025-france-tech-arena>
- Énoncé : `problem-statement/LightChaser - Problem round 1.pdf`
