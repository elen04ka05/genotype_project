import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module): #позиционное кодирование, пока без него
    def __init__(self, d_model: int, max_len: int):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerEncoderLayer(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_heads: int,
            d_ff: int,
            dropout: float = 0.1,
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):

        x_norm = self.norm1(x)

        attn_out, _ = self.self_attn(
            x_norm,
            x_norm,
            x_norm,
        )

        x = x + attn_out

        x = x + self.ffn(self.norm2(x))

        return x


class GenomicTransformerEncoder(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            max_seq_len: int,
            d_model: int = 128,
            n_heads: int = 8,
            d_ff: int = 512,
            num_layers: int = 4,
            proj_dim: int = 64,
            dropout: float = 0.1,
            pad_id: int = 0,
            use_positional_encoding: bool = True,
    ):
        super().__init__()

        self.use_positional_encoding = use_positional_encoding

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id
        )

        if use_positional_encoding:
            self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.projector = nn.Linear(d_model, proj_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        if self.use_positional_encoding:
            x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.projector(x)
        return x


class AscochytaClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        pooled = x.mean(dim=1)
        return self.classifier(pooled)