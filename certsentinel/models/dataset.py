"""
PyTorch Dataset and DataLoader for phishing domain classification.

CSV format expected:
    url      → domain string (e.g. "paypa1-secure.com")
    label    → 1 = phishing, 0 = benign

Each item returns:
    input_ids       : LongTensor [MAX_LENGTH]
    attention_mask  : BoolTensor [MAX_LENGTH]  → False on PAD positions
    (side_features  : FloatTensor [9] — only when use_side_features=True)
    label           : FloatTensor scalar

Side features are the 9 pattern statistics from
ml.feature_contract.TRANSFORMER_SIDE_FEATURES (entropy, digit_ratio, ...),
computed on the fly from the domain string by the shared
features.feature_builder.build_transformer_side_features. They are returned
RAW (unnormalised); the CharTransformer head is expected to LayerNorm them
before concatenating to the [CLS] embedding.

use_side_features defaults to False so the existing train.py keeps working
until the CharTransformer head grows its side-feature input.
"""

import os
import sys

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from tokenizer import tokenize, PAD_ID, MAX_LENGTH

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from features.feature_builder import build_transformer_side_features
from ml.feature_contract import TRANSFORMER_SIDE_FEATURES


class DomainDataset(Dataset):
    def __init__(self, csv_path: str, use_side_features: bool = False):
        self.data = pd.read_csv(csv_path)
        self.use_side_features = use_side_features

        assert "domain" in self.data.columns, "CSV must have a 'domain' column"
        assert "label" in self.data.columns, "CSV must have a 'label' column"

        self.data = self.data.dropna(subset=["domain", "label"]).reset_index(drop=True)

        print(f"Loaded {len(self.data)} domains")
        print(f"  Phishing (1): {self.data['label'].sum():.0f}")
        print(f"  Benign  (0): {(self.data['label'] == 0).sum()}")
        if use_side_features:
            print(f"  Side features: {len(TRANSFORMER_SIDE_FEATURES)} pattern statistics per domain")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        domain = str(self.data.loc[idx, "domain"])
        label  = float(self.data.loc[idx, "label"])

        input_ids = tokenize(domain)
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # True = real token, False = padding (transformer will ignore False positions)
        attention_mask = (input_ids != PAD_ID)

        if self.use_side_features:
            side = build_transformer_side_features(domain)
            side_tensor = torch.tensor(
                [float(side[k]) for k in TRANSFORMER_SIDE_FEATURES],
                dtype=torch.float,
            )
            return input_ids, attention_mask, side_tensor, torch.tensor(label, dtype=torch.float)

        return input_ids, attention_mask, torch.tensor(label, dtype=torch.float)


def get_dataloaders(csv_path: str, batch_size: int = 256, seed: int = 42,
                    use_side_features: bool = False):
    """
    Load dataset and split into train / val / test (80 / 10 / 10).
    Returns three DataLoaders ready for training.
    """
    dataset = DomainDataset(csv_path, use_side_features=use_side_features)
    total   = len(dataset)

    train_size = int(0.8 * total)
    val_size   = int(0.1 * total)
    test_size  = total - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    print(f"\nSplit -> Train: {train_size} | Val: {val_size} | Test: {test_size}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(
        r"C:\Users\Naveen\Documents\pes\ccncs\implementation\certsentinel\data\raw\domains_balanced.csv",
        batch_size=4
    )

    batch = next(iter(train_loader))

    input_ids, attention_mask, labels = batch

    print("input_ids:", input_ids.shape)
    print("attention_mask:", attention_mask.shape)
    print("labels:", labels.shape)

    print("\nSample label:", labels[0].item())
    print("Sample tokens:", input_ids[0][:20])