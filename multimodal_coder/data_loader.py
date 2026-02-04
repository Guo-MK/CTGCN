# data_loader.py
import torch
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
import numpy as np


class MultiModalDataset(Dataset):
    def __init__(self, rna_path, img_path, label_path,
                 omics2_path=None, use_second_omics=False):
        """
        Args:
            rna_path: Path to the first omics feature file (currently RNA).
            img_path: Path to the WSI feature file.
            label_path: Path to the label file.
            omics2_path: Path to the second omics feature file (optional).
            use_second_omics: Whether to enable the second omics modality (True/False).
        """

        # Load RNA and image (WSI) features
        df_rna = pd.read_csv(rna_path, index_col=0)
        df_img = pd.read_csv(img_path, index_col=0)

        self.rna = df_rna.values  # [N, num_genes]
        self.img = df_img.values  # [N, num_img_feats]

        # Standardization policy: normalize RNA only (keep image features unchanged)
        self.rna = StandardScaler().fit_transform(self.rna)
        # self.img = StandardScaler().fit_transform(self.img)

        # Optional: second omics modality
        self.use_second_omics = bool(use_second_omics)
        self.omics2 = None

        if self.use_second_omics and (omics2_path is not None):
            df_o2 = pd.read_csv(omics2_path, index_col=0)
            self.omics2 = df_o2.values

            # Basic shape check to ensure aligned sample counts across modalities
            if not (self.omics2.shape[0] == self.rna.shape[0] == self.img.shape[0]):
                raise ValueError(
                    f"Sample count mismatch: RNA={self.rna.shape[0]}, WSI={self.img.shape[0]}, "
                    f"omics2={self.omics2.shape[0]}. Please align samples externally before loading."
                )

            # Optionally standardize the second omics modality (enabled here)
            self.omics2 = StandardScaler().fit_transform(self.omics2)

        # Load labels and encode to consecutive integers
        labels = pd.read_csv(label_path, index_col=0).values.squeeze()
        self.labels = LabelEncoder().fit_transform(labels)
        self.num_classes = len(set(self.labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        rna_tensor = torch.tensor(self.rna[idx], dtype=torch.float32)   # [num_genes]
        img_tensor = torch.tensor(self.img[idx], dtype=torch.float32)   # [num_img_feats]
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.use_second_omics and (self.omics2 is not None):
            omics2_tensor = torch.tensor(self.omics2[idx], dtype=torch.float32)
            # Tri-modal output: (rna, img, omics2, label)
            return rna_tensor, img_tensor, omics2_tensor, label_tensor
        else:
            # Bi-modal output (default): (rna, img, label)
            return rna_tensor, img_tensor, label_tensor
