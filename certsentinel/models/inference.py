"""
CertSentinel Stage 4A — Inference

Loads a trained CharTransformer checkpoint and produces two outputs
for every domain string:

    lexical_score  float        phishing probability [0.0, 1.0]
                                consumed by Stage 5 Fast Path Alert

    char_emb       np.ndarray   CLS embedding vector, shape (64,)
                                consumed by Stage 6 Campaign Intelligence

Usage as a library:
    from inference import load_model, score_domain
    model, device = load_model("best_char_transformer.pt")
    result = score_domain("paypa1-secure.com", model, device)

Usage as CLI:
    python inference.py paypa1-secure.com
    python inference.py paypa1-secure.com --checkpoint path/to/checkpoint.pt
    python inference.py paypa1-secure.com --threshold 0.7
"""

import sys
import argparse
import numpy as np
import torch

from tokenizer import tokenize, PAD_ID, MAX_LENGTH
from char_transformer_smoketest import CharTransformer

# Default paths
DEFAULT_CHECKPOINT = "best_char_transformer.pt"
DEFAULT_THRESHOLD  = 0.5


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str = DEFAULT_CHECKPOINT):
    """
    Load a trained CharTransformer from a checkpoint file.

    Returns:
        model  : CharTransformer in eval mode
        device : torch.device (cuda if available, else cpu)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CharTransformer()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, device


# ---------------------------------------------------------------------------
# Core scoring function
# ---------------------------------------------------------------------------

def score_domain(
    domain: str,
    model: CharTransformer,
    device: torch.device,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Score a single domain string.

    Args:
        domain : raw domain string e.g. "paypa1-secure.com"
        model  : loaded CharTransformer in eval mode
        device : torch.device

    Returns:
        {
            "domain"       : str,
            "lexical_score": float,        # phishing probability [0, 1]
            "char_emb"     : np.ndarray,   # CLS embedding, shape (64,)
            "prediction"   : str,          # "PHISHING" or "BENIGN"
        }
    """
    # Tokenize
    input_ids = tokenize(domain)
    input_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)   # [1, 128]

    # Attention mask
    attention_mask = (input_ids != PAD_ID)   # [1, 128]

    with torch.no_grad():
        logits, cls_emb = model(input_ids, attention_mask, return_embedding=True)
        # logits  : [1, 1]
        # cls_emb : [1, 64]

    lexical_score = torch.sigmoid(logits).item()
    char_emb      = cls_emb.squeeze(0).cpu().numpy()   # (64,)

    return {
        "domain":        domain,
        "lexical_score": round(lexical_score, 4),
        "char_emb":      char_emb,             # np.ndarray (64,) for downstream stages
        "prediction":    "PHISHING" if lexical_score >= threshold else "BENIGN",
    }


def score_batch(
    domains: list[str],
    model: CharTransformer,
    device: torch.device,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """
    Score a batch of domain strings efficiently.
    Useful for Stage 5 when processing a burst of CT log entries.

    Args:
        domains : list of domain strings
        model   : loaded CharTransformer in eval mode
        device  : torch.device

    Returns:
        list of dicts, one per domain (same format as score_domain)
    """
    # Tokenize all domains
    all_ids = [tokenize(d) for d in domains]
    input_ids = torch.tensor(all_ids, dtype=torch.long).to(device)       # [B, 128]
    attention_mask = (input_ids != PAD_ID)                                # [B, 128]

    with torch.no_grad():
        logits, cls_embs = model(input_ids, attention_mask, return_embedding=True)
        # logits   : [B, 1]
        # cls_embs : [B, 64]

    scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()              # (B,)
    embs   = cls_embs.cpu().numpy()                                       # (B, 64)

    results = []
    for i, domain in enumerate(domains):
        results.append({
            "domain":        domain,
            "lexical_score": round(float(scores[i]), 4),
            "char_emb":      embs[i],
            "prediction":    "PHISHING" if scores[i] >= threshold else "BENIGN",
        })

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CertSentinel Stage 4A — Score a domain for phishing likelihood"
    )
    parser.add_argument("domain",      type=str, help="Domain string to score")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help=f"Path to model checkpoint (default: {DEFAULT_CHECKPOINT})")
    parser.add_argument("--threshold",  type=float, default=DEFAULT_THRESHOLD,
                        help=f"Decision threshold (default: {DEFAULT_THRESHOLD})")

    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    model, device = load_model(args.checkpoint)
    print(f"Device: {device}\n")

    result = score_domain(args.domain, model, device, threshold=args.threshold)

    print(f"Domain          : {result['domain']}")
    print(f"Lexical Score   : {result['lexical_score']}")
    print(f"Prediction      : {result['prediction']}")
    print(f"Embedding Shape : {result['char_emb'].shape}")


if __name__ == "__main__":
    main()