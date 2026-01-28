# Détection de Pneumonie par Radiographie Thoracique

Projet de Deep Learning pour la détection automatique de pneumonie à partir d'images radiographiques thoraciques utilisant le transfer learning.

## Description

Ce projet implémente et compare plusieurs architectures de réseaux de neurones convolutifs (CNN) pour la classification binaire d'images médicales (Normal vs Pneumonie). L'objectif est d'améliorer la précision de détection au-delà de 90% en utilisant des techniques de transfer learning.

## Dataset

**Source**: [Chest X-Ray Images (Pneumonia) - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Ensemble | Normal | Pneumonie | Total |
|----------|--------|-----------|-------|
| Train    | 1,341  | 3,875     | 5,216 |
| Validation | 8    | 8         | 16    |
| Test     | 234    | 390       | 624   |
| **Total** | 1,583 | 4,273     | 5,856 |

## Structure du Projet

```
pneumonia-detection/
├── data/                      # Dataset (non inclus - télécharger séparément)
│   └── chest_xray/
│       ├── train/
│       ├── val/
│       └── test/
├── src/                       # Code source
│   ├── models/                # Architectures des modèles
│   │   ├── baseline_cnn.py    # CNN de base
│   │   └── transfer_learning.py
│   ├── training/              # Utilitaires d'entraînement
│   │   └── trainer.py
│   ├── evaluation/            # Métriques et évaluation
│   │   └── evaluator.py
│   └── utils/                 # Fonctions utilitaires
│       └── helpers.py
├── notebooks/                 # Notebooks Jupyter
│   ├── 01_Data_Exploration.ipynb
│   └── 02_Model_Training.ipynb
├── logs/                      # Résultats et visualisations
│   ├── figures/               # Graphiques générés
│   ├── resnet50_full/         # Résultats ResNet50
│   ├── exp2_efficientnet/     # Résultats EfficientNet
│   ├── exp3_densenet/         # Résultats DenseNet
│   └── exp4_baseline/         # Résultats Baseline
├── configs/                   # Fichiers de configuration
├── train.py                   # Script d'entraînement
├── evaluate.py                # Script d'évaluation
├── requirements.txt           # Dépendances Python
└── environment.yml            # Environnement Conda
```

## Installation

```bash
# Cloner le repository
git clone https://github.com/VOTRE_USERNAME/pneumonia-detection.git
cd pneumonia-detection

# Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

## Téléchargement du Dataset

```bash
# Via Kaggle API
pip install kaggle
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d data/
```

## Utilisation

### Entraînement

```bash
# Entraîner ResNet50
python train.py --data_dir ./data/chest_xray --model_name resnet50 --num_epochs 30

# Entraîner le modèle baseline
python train.py --data_dir ./data/chest_xray --model_type baseline --num_epochs 30
```

### Évaluation

```bash
python evaluate.py --checkpoint ./checkpoints/model_best.pth --data_dir ./data/chest_xray
```

### Notebooks

Les notebooks Jupyter permettent une exploration interactive :

1. **01_Data_Exploration.ipynb** - Analyse exploratoire du dataset
   - Distribution des classes
   - Visualisation des échantillons
   - Analyse des dimensions d'images
   - Démonstration de l'augmentation de données

2. **02_Model_Training.ipynb** - Entraînement et comparaison des modèles
   - Visualisation des résultats
   - Comparaison des architectures
   - Analyse des performances

## Résultats

### Performance des Modèles

| Modèle | Accuracy | Recall | Spécificité | F1-Score | AUC |
|--------|----------|--------|-------------|----------|-----|
| **ResNet50** | **91.83%** | 96.15% | **84.62%** | **0.9363** | 0.971 |
| DenseNet121 | 90.54% | 99.49% | 75.64% | 0.9293 | 0.980 |
| Baseline CNN | 86.06% | 94.62% | 71.79% | 0.8945 | 0.890 |
| EfficientNet-B0 | 85.58% | 96.92% | 66.67% | 0.8936 | 0.970 |

### Meilleur Modèle

**ResNet50** avec transfer learning atteint les meilleures performances globales :
- Accuracy de 91.83% (+5.77% vs baseline)
- Meilleur équilibre sensibilité/spécificité
- Recommandé pour un déploiement en production

### Visualisations Générées

Les figures sont disponibles dans `logs/figures/` :
- `distribution_classes.png` - Distribution des classes
- `augmentation_donnees.png` - Exemples d'augmentation
- `comparaison_modeles.png` - Comparaison des performances
- `confusion_matrix.png` - Matrices de confusion (par modèle)
- `roc_curve.png` - Courbes ROC (par modèle)

## Technologies Utilisées

- **Python** 3.8+
- **PyTorch** 2.0+ avec support MPS (Apple Silicon)
- **torchvision** - Modèles pré-entraînés et transformations
- **scikit-learn** - Métriques d'évaluation
- **matplotlib/seaborn** - Visualisations
- **Jupyter** - Notebooks interactifs

## Auteur

**GHANINOU Ayoub**

## Licence

MIT License
