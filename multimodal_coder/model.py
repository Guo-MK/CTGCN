# model.py
import snf
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import (
    TransformerEncoder, TransformerEncoderLayer,
    TransformerDecoder, TransformerDecoderLayer
)
import os
import numpy as np
import pandas as pd
import random
import copy
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score
from collections import Counter


def set_seed(seed=42):
    """
    Set random seeds for Python, NumPy, and PyTorch to improve reproducibility.
    Note: cudnn deterministic settings may reduce performance.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # For GPU usage
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(46)


# ----------------------------- Positional Encoding ----------------------------- #
class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding (batch-first).

    Input shape:
      x: [B, T, D]
    Output shape:
      [B, T, D]
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ----------------------------- EncoderState ----------------------------- #
class EncoderState:
    """
    A lightweight container used by some encoder/decoder interfaces.
    """
    def __init__(self, memory, mask_padding_x=None, mask_x=None):
        self.memory = memory
        self.mask_padding_x = mask_padding_x
        self.mask_x = mask_x


# ----------------------------- Cross-Attention Encoder ----------------------------- #
class CustomCrossAttentionLayer(nn.Module):
    """
    A single cross-attention block:
      - MultiheadAttention(query <- key/value)
      - Residual + LayerNorm
      - Feedforward (GELU) + Residual + LayerNorm

    This layer stores the attention weights from the last forward pass.
    """
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.GELU()
        self.last_attn_weights = None

    def forward(self, query, key_value):
        attn_output, attn_weights = self.multihead_attn(
            query, key_value, key_value,
            need_weights=True,
            average_attn_weights=False
        )
        # attn_weights: [B, H, tgt_len, src_len]
        self.last_attn_weights = attn_weights.detach().cpu()

        query = query + self.dropout1(attn_output)
        query = self.norm1(query)

        ff = self.linear2(self.dropout2(self.activation(self.linear1(query))))
        query = query + self.dropout3(ff)
        query = self.norm2(query)
        return query


class CrossAttentionEncoder(nn.Module):
    """
    A stack of CustomCrossAttentionLayer blocks with positional encoding.
    Returns the output features and (optionally) the attention weights from the first layer.
    """
    def __init__(self, d_model=1024, n_heads=8, d_ff=1024, dropout=0.1, n_layers=2):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            CustomCrossAttentionLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.all_attn_weights = []

    def forward(self, query, key_value):
        query = self.pos_encoding(query)
        key_value = self.pos_encoding(key_value)

        attn = None
        for i, layer in enumerate(self.layers):
            query = layer(query, key_value)
            if i == 0:
                attn = layer.last_attn_weights.detach().cpu()  # [B, H, T, S]
        return query, attn


# ----------------------------- Self-Attention Encoder ----------------------------- #
class CustomTransformerEncoderLayer(nn.Module):
    """
    A simplified Transformer encoder layer that exposes self-attention weights.

    This layer stores the attention weights from the last forward pass:
      last_attn_weights: [B, H, N, N]
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = getattr(F, activation)
        self.last_attn_weights = None

    def forward(self, src):
        attn_output, attn_weights = self.self_attn(
            src, src, src,
            need_weights=True,
            average_attn_weights=False
        )
        self.last_attn_weights = attn_weights.detach().cpu()  # [B, H, N, N]

        src = src + self.dropout1(attn_output)
        src = self.norm1(src)

        ff_output = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(ff_output)
        src = self.norm2(src)
        return src


class SelfAttentionEncoder(nn.Module):
    """
    A stack of CustomTransformerEncoderLayer blocks with positional encoding.
    Returns the output features and the attention weights from the first layer.
    """
    def __init__(self, d_model=1024, d_ff=1024, n_heads=8, n_layers=2, dropout=0.1):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        self.all_attn_weights = []

    def forward(self, x):
        x = self.pos_encoding(x)

        attn = None
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == 0:
                attn = layer.last_attn_weights.detach().cpu()  # [B, H, N, N]
        return x, attn


# ----------------------------- GCN Classifier ----------------------------- #
class GCNClassifier(nn.Module):
    """
    A two-layer GCN classifier for node-level logits.

    Inputs:
      x:           [N, F] node features
      edge_index:  [2, E] COO edge index
      edge_weight: [E]    optional edge weights (similarities)
    Outputs:
      logits:      [N, num_classes]
    """
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Initialize GCN layers once to avoid re-creating modules in forward()
        self.gcn1 = GCNConv(input_dim, hidden_dim, normalize=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, num_classes, normalize=False)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight=None):
        x = F.relu(self.gcn1(x, edge_index, edge_weight))
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.gcn2(x, edge_index, edge_weight)
        return x


# ----------------------------- Full Model ----------------------------- #
class MultiModalNet(nn.Module):
    """
    Multi-modal network combining:
      - Token-level embeddings for each modality (RNA / WSI / optional Omics2)
      - Modality-specific self-attention encoders
      - Optional bidirectional cross-attention (RNA<->WSI)
      - Optional fusion self-attention (fuser)
      - Graph-based classification using a GCN over sample-level pooled representations

    Notes:
      - Attention matrices can be collected by setting self.save_attention=True.
      - Cross-attention is currently disabled when a third modality is enabled.
    """
    def __init__(
        self,
        gene_dim,
        wsi_dim,
        num_classes,
        d_model,
        d_ff,
        n_heads,
        n_layers,
        dropout,
        gcn_hidden_dim,
        use_contrastive=True,
        use_fuser=True,
        use_cross_attn=True,
        omics2_dim=None,
        use_second_omics=False,
    ):
        super().__init__()
        self.save_attention = False
        self.d_model = d_model
        self.rna_input_dim = gene_dim
        self.pre_gcn_norm = nn.LayerNorm(d_model)

        # Feature switches
        self.use_contrastive = use_contrastive
        self.use_fuser = use_fuser
        self.use_cross_attn = use_cross_attn
        self.use_second_omics = use_second_omics
        self.omics2_dim = omics2_dim

        # Attention storage buffers (collected across batches)
        self.attn_rna_self_batches = []
        self.attn_wsi_self_batches = []
        self.attn_rna_to_wsi_batches = []
        self.attn_wsi_to_rna_batches = []

        # Input embedding layers (token-wise, feature dim assumed to be expanded as [B, T, 1])
        self.rna_embedding = nn.Linear(1, d_model)
        self.wsi_embedding = nn.Linear(1, d_model)
        if self.use_second_omics:
            self.omics2_embedding = nn.Linear(1, d_model)

        # Modality-specific self-attention encoders
        self.rna_encoder = SelfAttentionEncoder(
            d_model=d_model, d_ff=d_ff, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        self.wsi_encoder = SelfAttentionEncoder(
            d_model=d_model, d_ff=d_ff, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )
        if self.use_second_omics:
            self.omics2_encoder = SelfAttentionEncoder(
                d_model=d_model, d_ff=d_ff, n_heads=n_heads, n_layers=n_layers, dropout=dropout
            )

        # Optional cross-attention encoders (bidirectional between RNA and WSI)
        if self.use_cross_attn:
            self.cross_rna_to_wsi = CrossAttentionEncoder(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers
            )
            self.cross_wsi_to_rna = CrossAttentionEncoder(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers
            )
        else:
            self.cross_rna_to_wsi = None
            self.cross_wsi_to_rna = None

        # Token type and modality embeddings used after concatenation
        self.token_type_embedding = nn.Embedding(5, d_model)  # type ids: 0..4
        self.modality_embedding = nn.Embedding(3, d_model)    # modality ids: 0..2

        # Optional fusion encoder applied to concatenated tokens
        self.fuser = SelfAttentionEncoder(
            d_model=d_model, d_ff=d_ff, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )

        # Graph classifier operating on sample-level pooled representations
        self.gcn_classifier = GCNClassifier(
            input_dim=d_model, hidden_dim=gcn_hidden_dim, num_classes=num_classes
        )

        # Expose contrastive loss value for the training loop
        self.contrastive_loss_value = 0.0

    def mean_pooling(self, x):
        """
        Mean pooling over token dimension.
        """
        return x.mean(dim=1)

    def contrastive_loss(self, z1, z2, temperature=0.5):
        """
        InfoNCE-style contrastive loss over a batch using cosine similarity.
        """
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        batch_size = z1.size(0)

        representations = torch.cat([z1, z2], dim=0)  # [2B, D]
        similarity_matrix = F.cosine_similarity(
            representations.unsqueeze(1),
            representations.unsqueeze(0),
            dim=2,
        )

        # Positive pairs: each sample matches its paired view in the other half
        labels = torch.cat(
            [torch.arange(batch_size, 2 * batch_size), torch.arange(batch_size)],
            dim=0,
        ).to(z1.device)

        # Remove self-similarity
        mask = torch.eye(2 * batch_size, device=z1.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, float("-inf"))

        return F.cross_entropy(similarity_matrix / temperature, labels)

    def forward(self, rna, wsi, edge_index, edge_weight=None, omics2=None):
        """
        Forward pass.

        Inputs:
          rna:   [B, T_rna] or [B, T_rna, 1]
          wsi:   [B, T_wsi] or [B, T_wsi, 1]
          omics2: optional third modality [B, T_omics2] or [B, T_omics2, 1]
          edge_index / edge_weight: subgraph edges for the current batch of samples

        Output:
          logits: [B, num_classes] produced by the GCN classifier.
        """
        if self.use_second_omics and self.use_cross_attn:
            raise ValueError(
                "Cross-modal attention is not supported when the third modality is enabled. "
                "Please set use_cross_attn=False for the tri-modal setting."
            )

        # Ensure last dimension exists for token-wise linear embedding
        if rna.dim() == 2:
            rna = rna.unsqueeze(-1)
        if wsi.dim() == 2:
            wsi = wsi.unsqueeze(-1)
        if self.use_second_omics and (omics2 is not None) and omics2.dim() == 2:
            omics2 = omics2.unsqueeze(-1)

        # Token-wise embeddings
        rna_embed = self.rna_embedding(rna)
        wsi_embed = self.wsi_embedding(wsi)
        if self.use_second_omics and (omics2 is not None):
            omics2_embed = self.omics2_embedding(omics2)
        else:
            omics2_embed = None

        # Self-attention encoders (always for RNA/WSI)
        rna_self, attn_rna_self = self.rna_encoder(rna_embed)
        wsi_self, attn_wsi_self = self.wsi_encoder(wsi_embed)

        if self.use_second_omics and (omics2_embed is not None):
            omics2_self, attn_omics2_self = self.omics2_encoder(omics2_embed)
        else:
            omics2_self, attn_omics2_self = None, None

        # Optional cross-attention
        if self.use_cross_attn:
            rna_to_wsi, attn_rna_to_wsi = self.cross_rna_to_wsi(rna_embed, wsi_embed)
            wsi_to_rna, attn_wsi_to_rna = self.cross_wsi_to_rna(wsi_embed, rna_embed)
        else:
            rna_to_wsi, attn_rna_to_wsi = None, None
            wsi_to_rna, attn_wsi_to_rna = None, None

        # Sample-level pooled vectors
        rna_self_vec = self.mean_pooling(rna_self)
        wsi_self_vec = self.mean_pooling(wsi_self)

        if omics2_self is not None:
            omics2_vec = self.mean_pooling(omics2_self)
        else:
            omics2_vec = None

        if self.use_cross_attn:
            rna_to_wsi_vec = self.mean_pooling(rna_to_wsi)
            wsi_to_rna_vec = self.mean_pooling(wsi_to_rna)

        # Contrastive loss behavior depends on switches:
        # - If cross-attn is enabled: self vs cross representations (RNA and WSI)
        # - If cross-attn is disabled:
        #     - Tri-modal: average pairwise losses among (RNA, WSI, Omics2)
        #     - Bi-modal: RNA self vs WSI self
        if self.use_contrastive:
            if self.use_cross_attn:
                loss_rna = self.contrastive_loss(rna_self_vec, rna_to_wsi_vec)
                loss_wsi = self.contrastive_loss(wsi_self_vec, wsi_to_rna_vec)
                self.contrastive_loss_value = (loss_rna + loss_wsi) / 2.0
            else:
                if getattr(self, "use_second_omics", False) and (omics2_vec is not None):
                    loss_rw = self.contrastive_loss(rna_self_vec, wsi_self_vec)
                    loss_r3 = self.contrastive_loss(rna_self_vec, omics2_vec)
                    loss_w3 = self.contrastive_loss(wsi_self_vec, omics2_vec)
                    self.contrastive_loss_value = (loss_rw + loss_r3 + loss_w3) / 3.0
                else:
                    self.contrastive_loss_value = self.contrastive_loss(rna_self_vec, wsi_self_vec)
        else:
            self.contrastive_loss_value = torch.tensor(0.0, device=rna.device)

        # Token concatenation and token-type/modality ids:
        # - With cross-attn: concatenate [rna_self, rna_to_wsi, wsi_self, wsi_to_rna]
        # - Without cross-attn:
        #     - Tri-modal: concatenate [rna_self, wsi_self, omics2_self]
        #     - Bi-modal:  concatenate [rna_self, wsi_self]
        if self.use_cross_attn:
            fused = torch.cat([rna_self, rna_to_wsi, wsi_self, wsi_to_rna], dim=1)

            B, rna_T, _ = rna_self.shape
            wsi_T = wsi_self.shape[1]

            token_type_ids = [0] * rna_T + [1] * rna_T + [2] * wsi_T + [3] * wsi_T
            modality_ids = [0] * rna_T + [0] * rna_T + [1] * wsi_T + [1] * wsi_T
        else:
            if self.use_second_omics and (omics2_self is not None):
                fused = torch.cat([rna_self, wsi_self, omics2_self], dim=1)

                B, rna_T, _ = rna_self.shape
                wsi_T = wsi_self.shape[1]
                omics2_T = omics2_self.shape[1]

                token_type_ids = [0] * rna_T + [2] * wsi_T + [4] * omics2_T
                modality_ids = [0] * rna_T + [1] * wsi_T + [2] * omics2_T
            else:
                fused = torch.cat([rna_self, wsi_self], dim=1)

                B, rna_T, _ = rna_self.shape
                wsi_T = wsi_self.shape[1]

                token_type_ids = [0] * rna_T + [2] * wsi_T
                modality_ids = [0] * rna_T + [1] * wsi_T

        token_type_tensor = torch.tensor(token_type_ids, device=fused.device).unsqueeze(0).expand(B, -1)
        type_embed = self.token_type_embedding(token_type_tensor)

        modality_tensor = torch.tensor(modality_ids, device=fused.device).unsqueeze(0).expand(B, -1)
        mod_embed = self.modality_embedding(modality_tensor)

        fused = fused + type_embed + mod_embed

        # Optional fusion encoder on concatenated tokens
        if self.use_fuser:
            fused, _ = self.fuser(fused)

        # Build sample-level node features for the GCN
        fused_scalar = fused.mean(dim=1)  # [B, d_model]
        fused_scalar = self.pre_gcn_norm(fused_scalar)

        # Record attention weights if enabled
        if self.save_attention:
            self.attn_rna_self_batches.append(attn_rna_self)
            self.attn_wsi_self_batches.append(attn_wsi_self)
            if self.use_cross_attn and (attn_rna_to_wsi is not None):
                self.attn_rna_to_wsi_batches.append(attn_rna_to_wsi)
                self.attn_wsi_to_rna_batches.append(attn_wsi_to_rna)

        # Graph-based classification
        output = self.gcn_classifier(fused_scalar, edge_index, edge_weight)
        return output

    def save_all_attentions(self, output_dir):
        """
        Save all collected attention matrices as .npy files under output_dir/weights/.
        """
        weights_dir = os.path.join(output_dir, "weights")
        os.makedirs(weights_dir, exist_ok=True)

        def save_attn(name, attn_list):
            if not attn_list:
                print(f"Warning: no attention collected for {name}")
                return
            attn_cat = torch.cat(attn_list, dim=0)
            np.save(os.path.join(weights_dir, f"{name}.npy"), attn_cat.numpy())

        save_attn("attn_rna_self", self.attn_rna_self_batches)
        save_attn("attn_wsi_self", self.attn_wsi_self_batches)
        save_attn("attn_rna_to_wsi", self.attn_rna_to_wsi_batches)
        save_attn("attn_wsi_to_rna", self.attn_wsi_to_rna_batches)


# ----------------------------- SNF Graph Construction ----------------------------- #
def create_snf_affinity(rna_data, wsi_data, K=20, total_edges=17000):
    """
    Build a sparse SNF-fused adjacency matrix and return both:
      - PyG edge_index/edge_weight for the full graph
      - sparse_adj_np for downstream batch-level induced subgraph slicing

    Args:
      rna_data: numpy.ndarray, shape [N, ...]
      wsi_data: numpy.ndarray, shape [N, ...]
      K: SNF parameter for affinity construction and fusion
      total_edges: number of edges selected from the upper triangle (including diagonal)

    Returns:
      edge_index_full: torch.LongTensor, shape [2, E_full]
      edge_weight_full: torch.FloatTensor, shape [E_full]
      sparse_adj_np: numpy.ndarray, shape [N, N], containing selected edge weights (others are 0.0)
    """
    if rna_data.shape[0] != wsi_data.shape[0]:
        raise ValueError(
            f"RNA data ({rna_data.shape[0]}) and WSI data ({wsi_data.shape[0]}) "
            "must have the same number of samples."
        )

    # Step 1: SNF fusion of similarity matrices
    affinity_nets = snf.make_affinity([rna_data, wsi_data], metric="euclidean", K=K)
    fused_net = snf.snf(affinity_nets, K=K)  # [N, N]
    N = fused_net.shape[0]

    # Step 2: Select top edges from the upper triangle (including diagonal)
    upper_tri_indices = np.triu_indices(N, k=0)  # include diagonal
    upper_tri_values = fused_net[upper_tri_indices]
    sorted_idx = np.argsort(-upper_tri_values)  # descending
    top_n = min(total_edges, len(sorted_idx))
    selected_idx = sorted_idx[:top_n]

    selected_rows = upper_tri_indices[0][selected_idx]
    selected_cols = upper_tri_indices[1][selected_idx]

    # Step 3: Build a symmetric mask
    mask = np.zeros_like(fused_net, dtype=bool)
    mask[selected_rows, selected_cols] = True
    mask[selected_cols, selected_rows] = True  # symmetrize

    # Step 4: Construct sparse adjacency matrix
    sparse_adj_np = np.zeros_like(fused_net, dtype=np.float32)
    sparse_adj_np[mask] = fused_net[mask]

    # Step 5: Convert to PyG COO format
    edge_index_np = np.array(np.nonzero(sparse_adj_np))  # [2, E_full]
    edge_weight_np = sparse_adj_np[edge_index_np[0], edge_index_np[1]]

    edge_index_full = torch.tensor(edge_index_np, dtype=torch.long)
    edge_weight_full = torch.tensor(edge_weight_np, dtype=torch.float32)

    approx_single_edges = (edge_index_full.shape[1] - N) // 2
    print(
        f"Built sparse SNF graph: num_nodes={N}, total_edges={edge_index_full.shape[1]}, approx_single_edges={approx_single_edges}"
    )
    return edge_index_full, edge_weight_full, sparse_adj_np