# TNBC_Fusion
From foundation models to molecular modelling: An integrated machine learning framework for predicting anticancer activity against triple-negative breast cancer

# Description
This study presents an integrated machine learning and molecular-modelling framework to predict anticancer activity against TNBC. A dataset of 13,413 compounds across five TNBC cell lines was curated and processed using three pretrained foundation models to generate molecular embeddings. These representations were integrated through cross-attention fusion into a unified 256-dimensional latent space, capturing complementary molecular features. The fused dataset was divided into training and hold-out test sets using scaffold-based splitting to minimise structural overlap. LightGBM, XGBoost, and Explainable Boosting Machine (EBM) classifiers were trained, optimised using Optuna and evaluated through cross-validation. 

# Files
The repository has four Python files. The cross-attention-fusion.py has the code for generating the unified 256-bit embeddings from MolFormer, SELFormer and Uni-Mol2 embeddings. Other three .py files are for the machine learning models build in this study. The folder "Dataset" has the training and test dataset for reproducing the models.

# Requirements

CrossAttention-Molecular-Fusion/
│
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
│
├── src/
│   ├── cross_attention_fusion.py
│   ├── model.py
│   ├── preprocessing.py
│   └── evaluation.py
│
├── data/
│   ├── example/
│   │   ├── Molformer_embeddings.csv
│   │   ├── SELFormer_embeddings.csv
│   │   └── UniMol2_embeddings.csv
│   └── README.md
│
├── checkpoints/
│   └── README.md
│
├── results/
│   ├── example_fused_embeddings.csv
    └── modality_contributions.csv

