# campaign/clustering.py

"""
Domain clustering for CertSentinel Campaign Intelligence Module.

Pipeline:
  1. Extract char n-gram TF-IDF vectors from domain strings
  2. Compute cosine distance matrix
  3. Run DBSCAN to assign cluster_id per domain
  4. Return updated DomainRecord list

Designed to be swapped later:
  - TF-IDF vectors → real char_embedding from transformer
  - DBSCAN params  → tuned from evaluation results
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize

from campaign.models import DomainRecord

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# n-gram range for character-level TF-IDF
NGRAM_RANGE = (2, 4)

# DBSCAN params — tunable
DBSCAN_EPS        = 0.3   # cosine distance threshold
DBSCAN_MIN_SAMPLES = 2    # min domains to form a cluster

# Max features for TF-IDF vocabulary
MAX_FEATURES = 1024


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

STRIP_KEYWORDS = {
    "login", "secure", "verify", "account", "update", "billing",
    "support", "signin", "auth", "confirm", "validate", "portal",
    "access", "service", "help", "reset", "recovery", "alert",
    "notification", "check", "portal", "shop", "store",
}

def _extract_domain_core(domain: str) -> str:
    parts = domain.split(".")
    sld = parts[-2] if len(parts) >= 2 else parts[0]
    # Remove hyphens, split tokens, drop generic keywords
    tokens = sld.replace("-", " ").split()
    brand_tokens = [t for t in tokens if t not in STRIP_KEYWORDS]
    return " ".join(brand_tokens) if brand_tokens else sld

def vectorize_domains(
    domains: list[str],
    use_embeddings: Optional[list[list[float]]] = None,
) -> np.ndarray:
    """
    Convert domain strings → feature matrix.

    If use_embeddings provided (real transformer output):
      → use those directly (shape: N × 256)

    Otherwise:
      → char n-gram TF-IDF (shape: N × MAX_FEATURES)

    Returns L2-normalised matrix for cosine distance.
    """
    if use_embeddings is not None:
        log.info("Using real char embeddings from transformer.")
        X = np.array(use_embeddings, dtype=np.float32)
    else:
        log.info(f"Using TF-IDF char n-grams {NGRAM_RANGE} (transformer not yet available).")
        cores = [_extract_domain_core(d) for d in domains]
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=NGRAM_RANGE,
            max_features=MAX_FEATURES,
            sublinear_tf=True,
        )
        X = vectorizer.fit_transform(cores).toarray().astype(np.float32)

    # L2 normalise → cosine similarity = dot product
    X = normalize(X, norm="l2")
    return X


# ---------------------------------------------------------------------------
# DBSCAN clustering
# ---------------------------------------------------------------------------

def cluster_domains(
    records: list[DomainRecord],
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
    use_embeddings: bool = False,
) -> list[DomainRecord]:
    """
    Run DBSCAN on domain records. Assigns cluster_id to each record.

    cluster_id = -1 → noise (unclustered outlier)
    cluster_id >= 0 → member of cluster

    Args:
        records:         List of DomainRecord objects.
        eps:             Max cosine distance between cluster members.
        min_samples:     Min domains to form a cluster.
        use_embeddings:  If True, use record.char_embedding instead of TF-IDF.

    Returns:
        Records with cluster_id populated.
    """
    if not records:
        log.warning("No records to cluster.")
        return records

    domains = [r.domain for r in records]

    # Use real embeddings if available and requested
    embeddings = None
    if use_embeddings:
        if all(r.char_embedding is not None for r in records):
            embeddings = [r.char_embedding for r in records]
            log.info("All records have char_embedding → using transformer vectors.")
        else:
            missing = sum(1 for r in records if r.char_embedding is None)
            log.warning(f"{missing} records missing char_embedding → falling back to TF-IDF.")

    X = vectorize_domains(domains, use_embeddings=embeddings)

    log.info(f"Clustering {len(records)} domains  eps={eps}  min_samples={min_samples}")

    db = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    labels = db.fit_predict(X)

    # Write cluster_id back to records
    for record, label in zip(records, labels):
        record.cluster_id = int(label)

    # Summary
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = int((labels == -1).sum())
    log.info(f"Clusters found: {n_clusters}  |  Noise points: {n_noise}")

    return records


# ---------------------------------------------------------------------------
# Cluster summary
# ---------------------------------------------------------------------------

def cluster_summary(records: list[DomainRecord]) -> dict[int, list[str]]:
    """
    Return dict mapping cluster_id → list of domains.
    Excludes noise (cluster_id = -1).
    """
    groups: dict[int, list[str]] = defaultdict(list)
    for r in records:
        if r.cluster_id is not None and r.cluster_id >= 0:
            groups[r.cluster_id].append(r.domain)
    return dict(groups)


def print_cluster_report(records: list[DomainRecord]) -> None:
    """Print a human-readable clustering report."""
    groups  = cluster_summary(records)
    noise   = [r for r in records if r.cluster_id == -1]
    total   = len(records)
    n_noise = len(noise)

    print(f"\n{'='*60}")
    print(f"CLUSTERING REPORT")
    print(f"{'='*60}")
    print(f"Total domains  : {total}")
    print(f"Clusters found : {len(groups)}")
    print(f"Noise points   : {n_noise}  ({100*n_noise/total:.1f}%)")
    print(f"Clustered      : {total - n_noise}  ({100*(total-n_noise)/total:.1f}%)")

    print(f"\nTop clusters by size:")
    sorted_groups = sorted(groups.items(), key=lambda x: -len(x[1]))
    for cluster_id, domains in sorted_groups[:10]:
        print(f"\n  Cluster {cluster_id:>3}  ({len(domains)} domains)")
        for d in domains[:5]:
            print(f"    → {d}")
        if len(domains) > 5:
            print(f"    ... +{len(domains)-5} more")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    logging.basicConfig(level=logging.INFO)

    from mock_data import generate_mock_domains

    print("Generating mock data...")
    records = generate_mock_domains(
        phishing_campaigns=4,
        domains_per_campaign=50,
        benign_domains=200,
    )

    print(f"Total records: {len(records)}")

    records = cluster_domains(records)
    print_cluster_report(records)

    # Verify campaign infra alignment
    print(f"\n{'='*60}")
    print("INFRA vs CLUSTER ALIGNMENT CHECK")
    print(f"{'='*60}")

    groups = cluster_summary(records)
    for cluster_id, domains in sorted(groups.items(), key=lambda x: -len(x[1]))[:4]:
        # Find IPs used by this cluster
        cluster_records = [r for r in records if r.cluster_id == cluster_id]
        ips  = set(r.ip  for r in cluster_records)
        asns = set(r.asn for r in cluster_records)
        print(f"\n  Cluster {cluster_id}  ({len(domains)} domains)")
        print(f"    IPs  : {ips}")
        print(f"    ASNs : {asns}")
        print(f"    Sample domains:")
        for d in domains[:3]:
            print(f"      → {d}")