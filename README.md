# CTGCN

This repository implements **CTGCN**, a cross-modal Transformer-GCN architecture for breast cancer subtype classification that models bidirectional omics-histopathology interactions via symmetric cross-attention.

<img alt="image" src="workflow.png" />

## 🧠 Overview

CTGCN is composed of three main stages:

1. **Within-Modality Token Encoding**  
   Embeds omics and WSI-derived pathomic features as token sequences and learns modality-specific representations via self-attention encoders.


2. **Bidirectional Cross-Modal Interaction Modeling**  
   Applies symmetric cross-attention (omics→WSI and WSI→omics) to capture token-level, bidirectional associations across modalities.


3. **Graph-Based Patient Classification & Interpretation**  
   Constructs a patient graph and performs subtype prediction with a GCN, while extracting consensus modules from cross-attention matrices for interpretable cross-modal evidence.


## 🚀 Quick Start

First, please unzip the example dataset `BRCA.zip` for testing.

Before running the project, make sure you have Python installed (Python 3.8 is recommended; tested on Python 3.8.20). Then install the required packages:
```bash
# (1) Install core Python deps
pip install -r requirements.txt

# (2) Install PyTorch (match your CUDA runtime; your server torch reports cu121)
pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# (3) Install PyTorch Geometric (install with companion packages)
pip install torch-geometric==2.6.1 pyg-lib torch-scatter torch-sparse torch-cluster
```
Experiments were conducted on a Linux server running Ubuntu 22.04.5 LTS (kernel 5.15.0-160-generic) with 2× AMD EPYC 7742 (64-core) CPUs (total 128 logical CPUs) and 2.0 TiB system memory. The server provides 4× NVIDIA A100 PCIe GPUs (40 GB VRAM each). The installed NVIDIA driver is 535.274.02 (reported CUDA runtime capability 12.2), and the CUDA toolkit compiler is nvcc 12.9. We used Python 3.8.20 with PyTorch 2.4.1+cu121 (CUDA 12.1) and cuDNN 9.1, together with PyTorch Geometric 2.6.1 and snfpy for similarity network fusion.

After configuring the environment, please run the program as follows:
```bash
python -m multimodal_coder.run \
  --mode cv \
  --omics BRCA/RNA_selected_by_tukey_top720.csv \
  --wsi   BRCA/wsi_new_803_features.csv \
  --labels BRCA/clinical_intersection_803_filtered_final.csv \
  --folds 10 \
  --epochs 150 --batch_size 32 --lr 1e-3 \
  --d_model 64 --d_ff 128 --n_heads 8 --n_layers 2 --dropout 0.1 \
  --gcn_hidden_dim 64 --contrastive_weight 0.2 \
  --use_contrastive 1 --use_fuser 1 --use_cross_attn 1 --use_second_omics 0 \
  --output output/BRCA/cv/full
```

## ⚙️  Structure
```
CTGCN/
├── BRCA/                                      # Example input data (unzip BRCA.zip here)
│   ├── clinical_intersection_803_filtered_final.csv
│   ├── RNA_selected_by_tukey_top720.csv
│   └── wsi_new_803_features.csv
│
├── multimodal_coder/                           # Core implementation (Python package)
│   ├── __init__.py
│   ├── data_loader.py                          # Dataset loading + preprocessing (omics / WSI / optional omics2)
│   ├── model.py                                # CTGCN model (Transformer + Cross-Attn + GCN) + SNF graph builder
│   ├── train.py                                # Training / CV / Train_Val_Test / Test pipelines + subgraph slicing
│   ├── run.py                                  # CLI entry (mode dispatch + sanity checks + output dirs)
│   └── utils.py                                # Utilities (e.g., loss curve plotting)
│
├── workflow.png                                # Overview figure (optional)
├── requirements.txt                            # Python dependencies
└── README.md                                   # Project documentation
│
└── output/                                     # All outputs are written here (user-specified via --output)
    └── BRCA/
        ├── cv/
        │   ├── full/                            # Full model (example)
        │   │   ├── cv_summary.csv               # Fold summary + MEAN/STD rows (written at the end of CV)
        │   │   ├── fold_1/
        │   │   │   ├── models/
        │   │   │   │   └── best_model.pt
        │   │   │   ├── logs/
        │   │   │   │   ├── val_predictions.csv
        │   │   │   │   └── val_proba.csv
        │   │   │   └── weights/
        │   │   │       ├── attn_rna_self.npy
        │   │   │       ├── attn_wsi_self.npy
        │   │   │       ├── attn_rna_to_wsi.npy          # present only if use_cross_attn=1
        │   │   │       └── attn_wsi_to_rna.npy          # present only if use_cross_attn=1
        │   │   ├── fold_2/
        │   │   │   └── ... (same as fold_1)
        │   │   └── ...
        │   │
        │   ├── no_contrastive/                  # Ablation variants (example)
        │   │   └── ... (same structure as cv/full)
        │   ├── no_fuser/
        │   │   └── ... (same structure as cv/full)
        │   ├── no_cross_attn/
        │   │   └── ... (same structure as cv/full)
        │   └── tri_omics/                       # use_second_omics=1 variant (cross-attn disabled by design)
        │       └── ... (same structure as cv/full)
        │
        ├── Train_Val_Test/
        │   └── run_01/                           # One fixed split run (example)
        │       ├── models/
        │       │   └── best_model.pt
        │       ├── logs/
        │       │   ├── summary.csv               # val + test metrics summary
        │       │   ├── val_predictions.csv
        │       │   ├── val_proba.csv
        │       │   ├── test_predictions.csv
        │       │   ├── test_proba.csv
        │       │   ├── train_idx.csv             # optional index dumps
        │       │   ├── val_idx.csv
        │       │   └── test_idx.csv
        │       ├── splits/
        │       │   ├── train_idx.npy
        │       │   ├── val_idx.npy
        │       │   ├── test_idx.npy
        │       │   └── split_seed.txt
        │       └── weights/
        │           └── (only if you explicitly collect/save attentions in this mode)
        │
        └── test/
            └── external_set_01/                  # Evaluate a saved model on an external/test dataset
                ├── logs/
                │   ├── test_predictions.csv
                │   └── test_proba.csv
                └── (no training artifacts; uses --model_path)

```

## 🧪 Dataset

- **Histopathology (WSI)**  
  The TCGA histopathology whole-slide images can be accessed from the NCI Genomic Data Commons (GDC) Data Portal:  
  `https://portal.gdc.cancer.gov/`

- **Omics (TCGA)**  
  RNA-seq gene expression, RPPA protein expression, and PARADIGM pathway activity can be accessed from the UCSC Xena TCGA Hub:  
  `https://xenabrowser.net/datapages/`

## ⚙️ Requirements

```
Core (required)
- numpy==1.26.4
- scipy==1.13.1
- pandas==1.5.3
- scikit-learn==1.5.2
- matplotlib==3.9.2
- snfpy==0.2.2

Deep learning stack (environment-dependent)
- torch==2.4.1+cu121
- torchvision==0.19.1+cu121
- torchaudio==2.4.1+cu121
- torch-geometric==2.6.1
- pyg-lib
- torch-scatter
- torch-sparse
- torch-cluster
```

