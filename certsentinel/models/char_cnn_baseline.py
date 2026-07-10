"""
char_cnn_baseline.py — URLNet-style character-level CNN (prior-work baseline).

Reproduces the character-level branch of URLNet (Le et al., 2018, "URLNet:
Learning a URL Representation with Deep Learning for Malicious URL Detection"),
the canonical deep lexical baseline in this literature, adapted to the same
input contract as our CharTransformer:

  * Same tokenizer (models/tokenizer.py): [CLS]/[PAD]/[UNI] vocab of 42,
    MAX_LENGTH 128, registrable domains — NOT full URLs. URLNet scores URLs;
    path/query features don't exist at CT-log time, so the honest adaptation
    is its char branch on the registrable string. Sharing the tokenizer means
    any performance difference vs the transformer isolates ARCHITECTURE, not
    preprocessing.
  * Architecture per the paper's char-level branch: char embedding (32-d),
    parallel Conv1d banks with kernel widths 3/4/5/6 x 256 filters, ReLU,
    max-over-time pooling, concat -> FC 512 -> dropout 0.5 -> logit.
    (URLNet's word-level branch is meaningless for bare domains and omitted.)

Purpose in the paper: train this prior-work architecture on the naive corpus
(as prior work samples data) and on the confound-controlled corpus, then score
both on the aliveness-matched fusion eval set. The four numbers show how much
of a published-style result is dataset construction vs architecture.
"""

import torch
import torch.nn as nn

from tokenizer import VOCAB_SIZE, PAD_ID

EMBED_DIM = 32
KERNEL_WIDTHS = (3, 4, 5, 6)
N_FILTERS = 256
FC_DIM = 512
DROPOUT = 0.5


class CharCNNBaseline(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD_ID)
        self.convs = nn.ModuleList([
            nn.Conv1d(EMBED_DIM, N_FILTERS, kernel_size=w) for w in KERNEL_WIDTHS
        ])
        self.fc = nn.Sequential(
            nn.Linear(N_FILTERS * len(KERNEL_WIDTHS), FC_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(FC_DIM, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """input_ids [B, L], attention_mask [B, L] (True = real token) -> logits [B, 1]."""
        x = self.embedding(input_ids)                    # [B, L, E]
        # Zero out padding so max-pool can't select pad activations. padding_idx
        # keeps pad embeddings at zero only until weight updates; the mask is
        # the guarantee.
        x = x * attention_mask.unsqueeze(-1)
        x = x.transpose(1, 2)                            # [B, E, L]
        pooled = [conv(x).relu().amax(dim=2) for conv in self.convs]   # each [B, F]
        return self.fc(torch.cat(pooled, dim=1))         # [B, 1]
