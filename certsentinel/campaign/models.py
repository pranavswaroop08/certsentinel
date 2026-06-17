# campaign/models.py

"""
Core data models for the CertSentinel Campaign Intelligence Module.

DomainRecord is the central unit of data flowing through the pipeline.
Designed for incremental enrichment: fields are Optional where data
arrives from later pipeline stages (clustering, scoring, embedding).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class DomainRecord:
    """
    Represents a single domain observed in a Certificate Transparency log event.

    Fields are grouped by pipeline stage:

    Stage 0-1 (CT ingestion + X.509 parsing):
        domain, ip, asn, ns, timestamp

    Stage 3 (Feature engineering):
        lexical_score, infra_score

    Stage 4A (Character-level Transformer):
        char_embedding

    Stage 4B (XGBoost):
        infra_score (overwritten with model output)

    Stage 6 (Campaign Intelligence Module):
        cluster_id, campaign_id, risk_score
    """

    # ------------------------------------------------------------------
    # Stage 0-1: CT ingestion + X.509 parsing (always populated)
    # ------------------------------------------------------------------

    domain: str
    ip: str
    asn: str
    ns: str
    timestamp: datetime

    # ------------------------------------------------------------------
    # Stage 3: Feature engineering scores
    # ------------------------------------------------------------------

    lexical_score: Optional[float] = None
    """
    Output of the character-level transformer.
    Range: 0.0 (benign) to 1.0 (phishing).
    Populated after Stage 4A completes.
    """

    infra_score: Optional[float] = None
    """
    Output of the XGBoost infrastructure classifier.
    Range: 0.0 (benign) to 1.0 (phishing).
    Populated after Stage 4B completes.
    """

    # ------------------------------------------------------------------
    # Stage 4A: Character-level Transformer embedding
    # ------------------------------------------------------------------

    char_embedding: Optional[list[float]] = field(default=None)
    """
    256-dimensional character-level embedding vector.
    Produced by char_transformer.py.
    Used as input to DBSCAN clustering in campaign_module.py.
    Stored as list[float] for JSON serialisation compatibility.
    """

    # ------------------------------------------------------------------
    # Stage 6: Campaign Intelligence Module outputs
    # ------------------------------------------------------------------

    cluster_id: Optional[int] = None
    """
    DBSCAN cluster assignment.
    -1 = noise (unclustered outlier).
    Populated by clustering.py.
    """

    campaign_id: Optional[str] = None
    """
    UUID assigned after infrastructure-based cluster merging.
    Multiple cluster_ids may share a campaign_id if they
    share IP / ASN / NS infrastructure.
    Populated by campaign_module.py.
    """

    risk_score: Optional[float] = None
    """
    Final fused risk score after campaign context applied.
    Combination of lexical_score + infra_score + graph propagation.
    Range: 0.0 to 1.0.
    """

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def is_scored(self) -> bool:
        """True if both model scores are available."""
        return self.lexical_score is not None and self.infra_score is not None

    def is_clustered(self) -> bool:
        """True if DBSCAN has assigned a cluster (not noise)."""
        return self.cluster_id is not None and self.cluster_id >= 0

    def is_campaign_assigned(self) -> bool:
        """True if a campaign_id has been assigned."""
        return self.campaign_id is not None

    def to_dict(self) -> dict:
        """Serialise to plain dict for JSON output / DynamoDB storage."""
        return {
            "domain":        self.domain,
            "ip":            self.ip,
            "asn":           self.asn,
            "ns":            self.ns,
            "timestamp":     self.timestamp.isoformat(),
            "lexical_score": self.lexical_score,
            "infra_score":   self.infra_score,
            "char_embedding": self.char_embedding,
            "cluster_id":    self.cluster_id,
            "campaign_id":   self.campaign_id,
            "risk_score":    self.risk_score,
        }

    def __repr__(self) -> str:
        return (
            f"DomainRecord("
            f"domain={self.domain!r}, "
            f"ip={self.ip!r}, "
            f"asn={self.asn!r}, "
            f"cluster_id={self.cluster_id}, "
            f"campaign_id={self.campaign_id!r}, "
            f"risk_score={self.risk_score}"
            f")"
        )