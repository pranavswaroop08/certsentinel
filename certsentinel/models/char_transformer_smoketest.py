"""
Character-Level Transformer for phishing domain classification.

Architecture:
    Embedding(42, 64)
    + Sinusoidal Positional Encoding
    4x TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, dropout=0.1)
    CLS token → Linear(64, 1) → logit

Stage 4A outputs (CertSentinel pipeline):
    lexical_score  : phishing probability [0, 1]  → Stage 5 Fast Path Alert
    char_emb       : CLS embedding [64]            → Stage 6 Campaign Intelligence

Changes from v1:
    forward() accepts return_embedding flag.
    When True  → returns (logits [B,1], cls_emb [B,64])
    When False → returns logits [B,1] only (default, training unchanged)
"""

import math
import torch
import torch.nn as nn

VOCAB_SIZE = 42
MAX_LENGTH = 128


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding from "Attention Is All You Need".
    Registered as a buffer: saved with checkpoints, moved to GPU, not trainable.
    """

    def __init__(self, d_model: int, max_len: int = MAX_LENGTH, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)   # [1, max_len, d_model]

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CharTransformer(nn.Module):
    """
    Character-level transformer classifier for phishing domain detection.

    Training usage (return_embedding=False, default):
        logits = model(input_ids, attention_mask)
        loss   = criterion(logits.squeeze(-1), labels)

    Inference usage (return_embedding=True):
        logits, cls_emb = model(input_ids, attention_mask, return_embedding=True)
        lexical_score   = torch.sigmoid(logits)   # [B, 1]
        char_emb        = cls_emb                 # [B, 64]
    """

    def __init__(
        self,
        vocab_size:      int   = VOCAB_SIZE,
        d_model:         int   = 64,
        nhead:           int   = 4,
        num_layers:      int   = 4,
        dim_feedforward: int   = 256,
        dropout:         float = 0.1,
        max_len:         int   = MAX_LENGTH,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=0,   # PAD_ID=0 always gets zero embedding
        )

        self.d_model = d_model

        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,    # Pre-LN: more stable training
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.classifier = nn.Linear(d_model, 1)

    def forward(
        self,
        input_ids:        torch.Tensor,          # [B, 128]  long
        attention_mask:   torch.Tensor,          # [B, 128]  bool, True = real token
        return_embedding: bool = False,          # set True for inference
    ):
        # 1. Embed + scale
        x = self.embedding(input_ids)            # [B, 128, 64]
        x = x * math.sqrt(self.d_model)         # scale by sqrt(64) = 8

        # 2. Positional encoding
        x = self.pos_encoding(x)                 # [B, 128, 64]

        # 3. Flip mask — PyTorch convention: True = ignore (PAD)
        padding_mask = ~attention_mask           # [B, 128]

        # 4. Transformer encoder
        x = self.transformer(x, src_key_padding_mask=padding_mask)  # [B, 128, 64]

        # 5. CLS token at position 0
        cls = x[:, 0, :]                         # [B, 64]

        # 6. Classification head — raw logit, no sigmoid
        logits = self.classifier(cls)            # [B, 1]

        if return_embedding:
            return logits, cls                   # logits [B,1], cls_emb [B,64]
        return logits                            # training default


if __name__ == "__main__":
    model = CharTransformer()

    input_ids      = torch.randint(1, VOCAB_SIZE, (4, MAX_LENGTH))
    attention_mask = torch.ones(4, MAX_LENGTH, dtype=torch.bool)
    attention_mask[:, 20:] = False

    # Test default (training mode)
    logits = model(input_ids, attention_mask)
    print(f"logits shape        : {logits.shape}")

    # Test with embedding (inference mode)
    logits, cls_emb = model(input_ids, attention_mask, return_embedding=True)
    print(f"logits shape        : {logits.shape}")
    print(f"cls_emb shape       : {cls_emb.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters    : {total_params:,}")