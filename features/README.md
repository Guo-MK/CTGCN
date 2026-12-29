# Data and model guide

## Data access

Download the repository from [GitHub](https://github.com/Guo-MK/CTGCN) and run the commands below from its root directory. Match rows by `Sample_ID`, the public TCGA sample barcode.

| File | Patients | Features | Contents |
| --- | ---: | ---: | --- |
| [WSI.csv](WSI.csv) | 803 | 275 | Standardized histopathology features |
| [RNAseq.csv](RNAseq.csv) | 803 | 876 | Union of genes selected across the ten training folds |
| [ssGSEA.csv](ssGSEA.csv) | 782 | 1,387 | Pathway scores |
| [RPPA.csv](RPPA.csv) | 667 | 281 | Protein measurements with missing values left blank |

The original TCGA-BRCA slides are available from the [NCI GDC](https://portal.gdc.cancer.gov/projects/TCGA-BRCA). For molecular data and PAM50 labels, select TCGA Breast Cancer in the [UCSC Xena TCGA Hub](https://xenabrowser.net/datapages/). The clinical matrix field is `PAM50Call_RNAseq`.

Follow the [GDC data use policy](https://gdc.cancer.gov/analyze-data/data-analysis-policies) and the terms of the source datasets. Do not attempt to identify participants. Please acknowledge the [TCGA Research Network](https://www.cancer.gov/tcga) and [cite UCSC Xena](https://xena.ucsc.edu/cite-us/) when using these resources.

## Environment

Use Python 3.8.20 in a clean environment.

```bash
python -m pip install -r requirements.txt
```

## Load a Table 2 checkpoint

The splits, gene indices and checkpoints apply only to WSI + RNA-seq. In [splits.csv](../splits.csv), `Fold` identifies the validation fold (1–10). Each fold used genes selected independently on its training patients. The union table supports checkpoint inference. Repeating feature selection from scratch requires the original 7,248 candidate genes.

```python
import numpy as np
import pandas as pd
import torch
from model import MultiModalNet

fold = 1
key = f"fold_{fold:02d}"
splits = pd.read_csv("splits.csv", index_col="Sample_ID")
rna = pd.read_csv("features/RNAseq.csv", index_col="Sample_ID").loc[splits.index]
wsi = pd.read_csv("features/WSI.csv", index_col="Sample_ID").loc[splits.index]
with np.load(f"feature_indices/{key}.npz", allow_pickle=False) as data:
    selected = rna.iloc[:, data["indices"]]
    assert np.array_equal(selected.columns, data["genes"])
    x_rna = (selected.to_numpy() - data["mean"]) / data["scale"]
x_wsi = wsi.to_numpy()
val = np.flatnonzero(splits["Fold"].to_numpy() == fold)
model = MultiModalNet(gene_dim=x_rna.shape[1])
state = torch.load(f"checkpoints/{key}.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
```

The zero-based `indices` exclude the ID column. Use the saved training-fold `mean` and `scale`, and keep WSI features in their supplied order.

## Forward pass

1. Build the transductive graph on all 803 rows with `snf.make_affinity([x_rna, x_wsi], metric="euclidean", K=20)` and `snf.snf(affinities, K=20)`. Keep the 17,000 largest upper-triangular entries including the diagonal, then mirror them.
2. Take consecutive batches of up to 32 validation rows in `val` order. For each induced subgraph, use local node indices, remove self-loops and apply PyG's `gcn_norm` with `add_self_loops=True`.
3. Call `model(rna_batch, wsi_batch, edge_index, edge_weight)` with float32 features and normalized weights, and a `torch.long` edge index of shape `[2, E]`. The four logits correspond to Luminal A, Luminal B, Basal-like and HER2-enriched, in that order.
