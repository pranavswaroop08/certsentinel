"""
PyTorch Dataset and DataLoader for phishing domain classification.

CSV format expected:
    url      → domain string (e.g. "paypa1-secure.com")
    label    → 1 = phishing, 0 = benign

Each item returns:
    input_ids       : LongTensor [MAX_LENGTH]
    attention_mask  : BoolTensor [MAX_LENGTH]  → False on PAD positions
    label           : FloatTensor scalar
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from tokenizer import tokenize, PAD_ID, MAX_LENGTH


class DomainDataset(Dataset):
    def __init__(self, csv_path: str):
        self.data = pd.read_csv(csv_path)

        assert "domain" in self.data.columns, "CSV must have a 'domain' column"
        assert "label" in self.data.columns, "CSV must have a 'label' column"

        self.data = self.data.dropna(subset=["domain", "label"]).reset_index(drop=True)

        print(f"Loaded {len(self.data)} domains")
        print(f"  Phishing (1): {self.data['label'].sum():.0f}")
        print(f"  Benign  (0): {(self.data['label'] == 0).sum()}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        domain = str(self.data.loc[idx, "domain"])
        label  = float(self.data.loc[idx, "label"])

        input_ids = tokenize(domain)
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # True = real token, False = padding (transformer will ignore False positions)
        attention_mask = (input_ids != PAD_ID)

        return input_ids, attention_mask, torch.tensor(label, dtype=torch.float)


def get_dataloaders(csv_path: str, batch_size: int = 256, seed: int = 42):
    """
    Load dataset and split into train / val / test (80 / 10 / 10).
    Returns three DataLoaders ready for training.
    """
    dataset = DomainDataset(csv_path)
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