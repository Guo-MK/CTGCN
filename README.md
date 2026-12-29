# CTGCN

**CTGCN** is a cross-modal Transformer–GCN that integrates histopathology and molecular omics data for breast cancer classification and consensus module discovery.

<img alt="CTGCN workflow, bidirectional cross-attention and consensus module identification" src="workflow.png" />

## 🧠 Overview

1. **Within-modality encoding**  
   Separate Transformer encoders learn relationships among whole-slide image (WSI) features and among molecular features.

2. **Bidirectional cross-attention**  
   Each modality attends to the other. A fusion encoder combines the resulting cross-modal representations with the within-modality representations.

3. **Patient classification and consensus module discovery**  
   A graph convolutional network classifies patients on a similarity graph built by similarity network fusion (SNF). Cross-attention patterns are analyzed separately to identify recurring associations between histopathological and molecular features.

## 🚀 Quick Start

See the [data and model guide](features/README.md) for data sources, environment setup and checkpoint loading.

The ten checkpoints correspond to **WSI + RNA-seq for four-class PAM50 classification in Table 2**. Use each checkpoint with its matching fold and gene order.

## ⚙️ Repository Structure

| Path | Contents |
| --- | --- |
| [features/](features/) | WSI, RNA-seq, ssGSEA and RPPA feature tables |
| [splits.csv](splits.csv) | Patient-level validation fold assignments |
| [feature_indices/](feature_indices/) | Ordered gene indices and training-fold scaling parameters |
| [checkpoints/](checkpoints/) | One CTGCN state dictionary per fold |
| [model.py](model.py) | CTGCN architecture and forward pass |
| [requirements.txt](requirements.txt) | Python dependencies |

The earlier implementation in `multimodal_coder/` and example data in `BRCA/` predate the fold-specific models. Use the files listed above with the current checkpoints.

## 🧪 Dataset

The study pairs TCGA-BRCA histopathology with RNA-seq gene expression, ssGSEA pathway scores or RPPA protein expression. The feature tables cover 803, 782 and 667 matched patients, respectively.

We thank the participants and investigators of [The Cancer Genome Atlas](https://www.cancer.gov/tcga) and the [UCSC Xena](https://xena.ucsc.edu/) team.
