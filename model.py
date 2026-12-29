import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class CustomCrossAttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, query, key_value):
        attn_output, _ = self.multihead_attn(
            query, key_value, key_value, need_weights=False, average_attn_weights=False
        )
        query = self.norm1(query + self.dropout1(attn_output))
        ff = self.linear2(self.dropout2(self.activation(self.linear1(query))))
        return self.norm2(query + self.dropout3(ff))


class CrossAttentionEncoder(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, n_layers, dropout):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            CustomCrossAttentionLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, query, key_value):
        query = self.pos_encoding(query)
        key_value = self.pos_encoding(key_value)
        for layer in self.layers:
            query = layer(query, key_value)
        return query


class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = getattr(F, activation)

    def forward(self, src):
        attn_output, _ = self.self_attn(
            src, src, src, need_weights=False, average_attn_weights=False
        )
        src = self.norm1(src + self.dropout1(attn_output))
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(ff_output))


class SelfAttentionEncoder(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, n_layers, dropout):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x):
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x)
        return x


class GCNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_dim, normalize=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, num_classes, normalize=False)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight=None):
        x = F.relu(self.gcn1(x, edge_index, edge_weight))
        x = self.dropout(self.bn1(x))
        return self.gcn2(x, edge_index, edge_weight)


class MultiModalNet(nn.Module):
    def __init__(
        self, gene_dim, wsi_dim=275, num_classes=4, d_model=64, d_ff=128,
        n_heads=8, n_layers=2, dropout=0.1, gcn_hidden_dim=64
    ):
        super().__init__()
        self.gene_dim = gene_dim
        self.wsi_dim = wsi_dim
        self.pre_gcn_norm = nn.LayerNorm(d_model)
        self.rna_embedding = nn.Linear(1, d_model)
        self.wsi_embedding = nn.Linear(1, d_model)
        self.rna_encoder = SelfAttentionEncoder(d_model, d_ff, n_heads, n_layers, dropout)
        self.wsi_encoder = SelfAttentionEncoder(d_model, d_ff, n_heads, n_layers, dropout)
        self.cross_rna_to_wsi = CrossAttentionEncoder(d_model, d_ff, n_heads, n_layers, dropout)
        self.cross_wsi_to_rna = CrossAttentionEncoder(d_model, d_ff, n_heads, n_layers, dropout)
        self.token_type_embedding = nn.Embedding(5, d_model)
        self.modality_embedding = nn.Embedding(3, d_model)
        self.fuser = SelfAttentionEncoder(d_model, d_ff, n_heads, n_layers, dropout)
        self.gcn_classifier = GCNClassifier(d_model, gcn_hidden_dim, num_classes)

    def forward(self, rna, wsi, edge_index, edge_weight=None):
        if rna.size(1) != self.gene_dim or wsi.size(1) != self.wsi_dim:
            raise ValueError("Feature counts do not match the model configuration")
        if rna.dim() == 2:
            rna = rna.unsqueeze(-1)
        if wsi.dim() == 2:
            wsi = wsi.unsqueeze(-1)
        rna = self.rna_embedding(rna)
        wsi = self.wsi_embedding(wsi)
        rna_self = self.rna_encoder(rna)
        wsi_self = self.wsi_encoder(wsi)
        rna_cross = self.cross_rna_to_wsi(rna, wsi)
        wsi_cross = self.cross_wsi_to_rna(wsi, rna)

        fused = torch.cat([rna_self, rna_cross, wsi_self, wsi_cross], dim=1)
        nr, nw = self.gene_dim, self.wsi_dim
        token_ids = torch.tensor([0] * nr + [1] * nr + [2] * nw + [3] * nw, device=fused.device)
        modality_ids = torch.tensor([0] * (2 * nr) + [1] * (2 * nw), device=fused.device)
        fused = fused + self.token_type_embedding(token_ids) + self.modality_embedding(modality_ids)
        fused = self.fuser(fused)
        pooled = self.pre_gcn_norm(fused.mean(dim=1))
        return self.gcn_classifier(pooled, edge_index, edge_weight)
