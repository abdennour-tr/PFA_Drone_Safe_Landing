# Identification de Zones d'Atterrissage Sécurisées et Évitement d'Obstacles pour Drones Autonomes en Conditions Réelles

Ce projet industriel complet de fin d'études met en œuvre un pipeline d'apprentissage profond et de vision par ordinateur pour détecter de manière autonome les zones d'atterrissage d'urgence sécurisées pour les drones et éviter les obstacles en temps réel.

Le pipeline repose sur une architecture **Attention U-Net** (et **U-Net++**) avec un encodeur pré-entraîné **EfficientNet-b0**, optimisée pour le déploiement sur cibles embarquées (Edge AI).

---

## 1. Structure du Projet

Le projet respecte scrupuleusement la structure industrielle suivante :

```
project/ (c:\Users\ATRARI\Desktop\ENIAD\PFA_2)
│
├── configs/
│   └── config.yaml             # Paramètres et hyperparamètres du projet
│
├── dataset/                    # Dossier virtuel d'accès au dataset (Jonctions Windows)
│   ├── images/                 # Lien vers les images originales (.jpg)
│   └── masks/                  # Lien vers les masques sémantiques (.png)
│
├── src/
│   ├── data/
│   │   ├── dataset.py          # Dataset PyTorch, conversion RGB et augmentations
│   │   └── datamodule.py       # Séparation Train/Val/Test et DataLoaders
│   │
│   ├── models/
│   │   ├── attention_unet.py   # Modèle Attention U-Net avec Deep Supervision
│   │   └── unet_plusplus.py    # Modèle U-Net++ (Nested UNet) pour comparaison
│   │
│   ├── training/
│   │   ├── losses.py           # Dice Loss + CrossEntropy et supervision profonde
│   │   ├── metrics.py          # Calcul de l'IoU, mIoU, F1/Dice, Precision, Recall
│   │   └── trainer.py          # Loop d'entraînement (AMP, Early Stopping, TensorBoard)
│   │
│   ├── evaluation/
│   │   └── evaluator.py        # Évaluation finale du test set et visualisations
│   │
│   ├── deployment/
│   │   ├── export.py           # Export du modèle vers ONNX / TensorRT
│   │   ├── benchmark.py        # Benchmark FPS & Latence (PyTorch, ONNX)
│   │   └── landing_zone.py     # Algorithme d'identification de zone sécurisée (Distance Transform)
│   │
│   └── utils/
│       ├── colormap.py         # Table des 24 classes et conversion de couleurs
│       ├── logger.py           # Utilitaire de logging
│       └── optimization.py     # Routines de Quantification dynamique et Pruning
│
├── notebooks/                  # Dossier pour notebooks de recherche
├── experiments/                # Dossier pour logs d'expérimentations
├── outputs/                    # Sorties : Checkpoints, rapports, prédictions
├── docs/                       # Rapport technique du projet
├── tests/
│   └── test_pipeline.py        # Suite de tests unitaires
│
├── requirements.txt            # Liste des dépendances python
├── train.py                    # Script racine d'entraînement
├── infer.py                    # Script racine d'inférence (Drone Safe Landing)
├── export.py                   # Script racine d'optimisation et d'export
└── README.md                   # Ce fichier d'aide
```

---

## 2. Installation et Configuration

### 2.1 Dépendances
Installez les bibliothèques requises en exécutant :
```bash
pip install -r requirements.txt
```

### 2.2 Dataset
Le dataset Graz Semantic Drone contient 400 images haute résolution (6000x4000). Pour optimiser l'espace disque sans copier les fichiers, le script d'initialisation a créé des **jonctions de répertoires** Windows sous `dataset/images` et `dataset/masks` pointant vers les répertoires originaux.

---

## 3. Guide de Démarrage Rapide

Le projet comprend trois scripts principaux à la racine pour orchestrer les différentes étapes :

### 3.1 Entraînement (`train.py`)
Pour lancer l'entraînement sémantique (Dice + CrossEntropy, AdamW, Cosine Annealing, Early Stopping, TensorBoard) :
```bash
python train.py
```
**Fonctionnalités :**
- Charge les données et les sépare en Train (70%), Val (15%), Test (15%).
- Applique les augmentations robustes `Albumentations` (flips, rotations, bruits, contrastes).
- Entraîne le modèle **Attention U-Net** ou **U-Net++** (configuré dans `configs/config.yaml`).
- Enregistre les métriques dans TensorBoard (`outputs/logs/`) et sauvegarde le meilleur modèle dans `outputs/checkpoints/best_model.pth`.
- À la fin, exécute l'évaluation sur le test set et génère 5 overlays visuels de prédiction dans `outputs/predictions/`.

Pour suivre l'entraînement en direct avec TensorBoard :
```bash
tensorboard --logdir=outputs/logs/
```

### 3.2 Inférence de Zone d'Atterrissage Drone (`infer.py`)
Ce script exécute la prédiction de segmentation, puis applique la **Transformée de Distance** pour localiser la plus grande zone circulaire exempte d'obstacles.
```bash
python infer.py --image dataset/images/000.jpg
```
*(Si aucun argument `--image` n'est fourni, le script prend par défaut la première image disponible dans le dossier de données).*

**Résultats retournés :**
- Log des coordonnées du centre $(X, Y)$ de la zone d'atterrissage.
- Rayon disponible de la zone (en pixels à l'échelle d'origine).
- Score de sécurité basé sur la formule :
  $$\text{SafeScore} = \text{free\_area} - \text{obstacle\_penalty}$$
  (Pénalise fortement la proximité avec des obstacles critiques comme les humains, chiens, voitures, piscines ou l'eau).
- Niveau de confiance (basé sur la probabilité sémantique de la zone).
- Sauvegarde de l'image annotée `outputs/predictions/landing_zone_result.png` et du masque sémantique `outputs/predictions/segmentation_overlay.png`.

### 3.3 Déploiement et Benchmarks (`export.py`)
Ce script compile le modèle pour le déploiement Edge AI :
```bash
python export.py
```
**Fonctionnalités :**
- Exporte le modèle entraîné vers **ONNX** (`outputs/model.onnx`) avec axes dynamiques.
- Propose la compilation vers **TensorRT** (`outputs/model.engine`) si `trtexec` est installé sur la machine cible (ex. NVIDIA Jetson).
- Effectue une **Quantification Dynamique INT8** (sauvegardée dans `outputs/checkpoints/quantized_model.pth`) pour accélérer le modèle sur CPU.
- Exécute un benchmark comparatif et affiche un tableau récapitulatif de la latence (ms) et des images par seconde (**FPS**) pour les moteurs PyTorch FP32, PyTorch INT8 et ONNX Runtime.

---

## 4. Tests Unitaires (`tests/test_pipeline.py`)

Une suite de tests unitaires complète valide le bon fonctionnement de tous les modules :
```bash
python -m unittest tests/test_pipeline.py
```
Les tests couvrent :
1. Les fonctions de conversion de couleurs bidirectionnelles RGB/ClassID (LUT $\mathcal{O}(1)$).
2. Les dimensions de sortie du réseau Attention U-Net en mode entraînement (avec Deep Supervision) et évaluation.
3. Les dimensions de sortie de U-Net++.
4. Le calcul de la fonction de perte combinée et sa rétropropagation du gradient.
5. La justesse géométrique de l'algorithme d'identification de zone d'atterrissage sur une carte de probabilités synthétique.
