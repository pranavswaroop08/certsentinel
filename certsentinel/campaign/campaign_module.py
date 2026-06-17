# campaign/campaign_module.py

"""
Campaign Intelligence Module for CertSentinel.

Takes clustered DomainRecords (cluster_id assigned by clustering.py)
and merges clusters sharing infrastructure (IP / ASN / NS) into
unified campaigns with stable campaign_id UUIDs.

Pipeline position:
  clustering.py → [campaign_module.py] → pivot_engine.py

Swap points:
  - infra_score: currently None → real XGBoost score later
  - char_embedding: currently None → real transformer output later
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from campaign.models import DomainRecord

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Campaign dataclass
# ---------------------------------------------------------------------------

@dataclass
class Campaign:
    """
    Represents a merged phishing campaign.
    One campaign = one or more DBSCAN clusters sharing infrastructure.
    """

    campaign_id: str
    cluster_ids: list[int]

    # Infrastructure fingerprint
    ips:  set[str] = field(default_factory=set)
    asns: set[str] = field(default_factory=set)
    ns:   set[str] = field(default_factory=set)

    # Domains
    domains: list[str] = field(default_factory=list)

    # Temporal
    first_seen: Optional[datetime] = None
    last_seen:  Optional[datetime] = None

    # Scoring
    mean_infra_score:   Optional[float] = None
    mean_lexical_score: Optional[float] = None
    risk_score:         Optional[float] = None

    # Growth tracking
    domain_count_24h: int = 0
    domain_count_48h: int = 0
    domain_count_72h: int = 0
    growth_rate:      float = 0.0   # domains per hour

    @property
    def size(self) -> int:
        return len(self.domains)

    @property
    def duration_hours(self) -> Optional[float]:
        if self.first_seen and self.last_seen:
            return (self.last_seen - self.first_seen).total_seconds() / 3600
        return None

    def to_dict(self) -> dict:
        return {
            "campaign_id":        self.campaign_id,
            "cluster_ids":        self.cluster_ids,
            "ips":                sorted(self.ips),
            "asns":               sorted(self.asns),
            "ns":                 sorted(self.ns),
            "domains":            self.domains,
            "size":               self.size,
            "first_seen":         self.first_seen.isoformat() if self.first_seen else None,
            "last_seen":          self.last_seen.isoformat() if self.last_seen else None,
            "duration_hours":     self.duration_hours,
            "mean_infra_score":   self.mean_infra_score,
            "mean_lexical_score": self.mean_lexical_score,
            "risk_score":         self.risk_score,
            "domain_count_24h":   self.domain_count_24h,
            "domain_count_48h":   self.domain_count_48h,
            "domain_count_72h":   self.domain_count_72h,
            "growth_rate":        self.growth_rate,
        }


# ---------------------------------------------------------------------------
# Infrastructure merge logic
# ---------------------------------------------------------------------------

def _build_infra_index(
    records: list[DomainRecord],
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]:
    """
    Build reverse-lookup: infra_value → [cluster_ids].
    Excludes noise (cluster_id = -1).
    """
    ip_to_clusters:  dict[str, list[int]] = defaultdict(list)
    asn_to_clusters: dict[str, list[int]] = defaultdict(list)
    ns_to_clusters:  dict[str, list[int]] = defaultdict(list)

    for r in records:
        if r.cluster_id is None or r.cluster_id < 0:
            continue
        cid = r.cluster_id
        if r.ip  and cid not in ip_to_clusters[r.ip]:
            ip_to_clusters[r.ip].append(cid)
        if r.asn and cid not in asn_to_clusters[r.asn]:
            asn_to_clusters[r.asn].append(cid)
        if r.ns  and cid not in ns_to_clusters[r.ns]:
            ns_to_clusters[r.ns].append(cid)

    return ip_to_clusters, asn_to_clusters, ns_to_clusters


def _union_find_merge(
    cluster_ids: list[int],
    ip_to_clusters:  dict[str, list[int]],
    asn_to_clusters: dict[str, list[int]],
    ns_to_clusters:  dict[str, list[int]],
) -> list[list[int]]:
    """
    Union-Find to merge clusters sharing any infra attribute.

    Two clusters A and B are merged if they share:
      - same IP, OR
      - same ASN, OR
      - same NS

    Returns list of merged groups (each group = one campaign).
    """
    parent = {cid: cid for cid in cluster_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    # Merge clusters sharing same infra
    for clusters in ip_to_clusters.values():
        for i in range(1, len(clusters)):
            union(clusters[0], clusters[i])

    for clusters in asn_to_clusters.values():
        for i in range(1, len(clusters)):
            union(clusters[0], clusters[i])

    for clusters in ns_to_clusters.values():
        for i in range(1, len(clusters)):
            union(clusters[0], clusters[i])

    # Group by root
    groups: dict[int, list[int]] = defaultdict(list)
    for cid in cluster_ids:
        groups[find(cid)].append(cid)

    return list(groups.values())


# ---------------------------------------------------------------------------
# Temporal analysis
# ---------------------------------------------------------------------------

def _temporal_stats(
    records: list[DomainRecord],
    campaign_id: str,
) -> dict:
    """Compute temporal stats for domains in a campaign."""
    now = datetime.now(tz=timezone.utc)
    campaign_records = [r for r in records if r.campaign_id == campaign_id]

    if not campaign_records:
        return {}

    timestamps = [r.timestamp for r in campaign_records if r.timestamp]
    if not timestamps:
        return {}

    first_seen = min(timestamps)
    last_seen  = max(timestamps)

    count_24h = sum(
        1 for ts in timestamps
        if (now - ts).total_seconds() <= 86400
    )
    count_48h = sum(
        1 for ts in timestamps
        if (now - ts).total_seconds() <= 172800
    )
    count_72h = sum(
        1 for ts in timestamps
        if (now - ts).total_seconds() <= 259200
    )

    duration_hours = (last_seen - first_seen).total_seconds() / 3600
    growth_rate = (
        len(timestamps) / duration_hours
        if duration_hours > 0 else float(len(timestamps))
    )

    return {
        "first_seen":       first_seen,
        "last_seen":        last_seen,
        "domain_count_24h": count_24h,
        "domain_count_48h": count_48h,
        "domain_count_72h": count_72h,
        "growth_rate":      round(growth_rate, 4),
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _compute_campaign_risk(
    records: list[DomainRecord],
    campaign_id: str,
) -> dict:
    """
    Compute aggregate risk scores for a campaign.
    Uses available infra_score / lexical_score from records.
    Falls back to 0.5 placeholder if scores not yet populated.
    """
    campaign_records = [r for r in records if r.campaign_id == campaign_id]

    infra_scores   = [r.infra_score   for r in campaign_records if r.infra_score   is not None]
    lexical_scores = [r.lexical_score for r in campaign_records if r.lexical_score is not None]

    mean_infra   = round(sum(infra_scores)   / len(infra_scores),   4) if infra_scores   else None
    mean_lexical = round(sum(lexical_scores) / len(lexical_scores), 4) if lexical_scores else None

    # Fused risk: average of available scores, else None
    available = [s for s in [mean_infra, mean_lexical] if s is not None]
    risk_score = round(sum(available) / len(available), 4) if available else None

    return {
        "mean_infra_score":   mean_infra,
        "mean_lexical_score": mean_lexical,
        "risk_score":         risk_score,
    }


# ---------------------------------------------------------------------------
# Main: assign campaign IDs
# ---------------------------------------------------------------------------

def assign_campaigns(records: list[DomainRecord]) -> tuple[list[DomainRecord], list[Campaign]]:
    """
    Main entry point for Campaign Intelligence Module.

    Steps:
      1. Build infra index from clustered records
      2. Union-Find merge clusters sharing IP/ASN/NS
      3. Assign stable campaign_id (UUID) to each merged group
      4. Compute temporal + risk stats per campaign
      5. Return updated records + Campaign objects

    Args:
        records: DomainRecords with cluster_id populated by clustering.py

    Returns:
        (updated_records, campaigns)
    """
    # Collect valid cluster IDs
    cluster_ids = list({
        r.cluster_id for r in records
        if r.cluster_id is not None and r.cluster_id >= 0
    })

    if not cluster_ids:
        log.warning("No clustered records found. Run clustering.py first.")
        return records, []

    log.info(f"Merging {len(cluster_ids)} clusters via infrastructure linking...")

    # Build infra index
    ip_idx, asn_idx, ns_idx = _build_infra_index(records)

    # Merge clusters → campaign groups
    merged_groups = _union_find_merge(cluster_ids, ip_idx, asn_idx, ns_idx)
    log.info(f"Merged into {len(merged_groups)} campaigns.")

    # Assign campaign_id to records
    campaigns: list[Campaign] = []

    for group in merged_groups:
        campaign_id = str(uuid.uuid4())
        group_set   = set(group)

        # Tag records
        group_records = []
        for r in records:
            if r.cluster_id in group_set:
                r.campaign_id = campaign_id
                group_records.append(r)

        # Collect infra
        ips  = {r.ip  for r in group_records if r.ip}
        asns = {r.asn for r in group_records if r.asn}
        ns   = {r.ns  for r in group_records if r.ns}
        domains = [r.domain for r in group_records]

        # Build Campaign object
        campaign = Campaign(
            campaign_id=campaign_id,
            cluster_ids=sorted(group),
            ips=ips,
            asns=asns,
            ns=ns,
            domains=domains,
        )

        # Temporal stats
        stats = _temporal_stats(records, campaign_id)
        campaign.first_seen       = stats.get("first_seen")
        campaign.last_seen        = stats.get("last_seen")
        campaign.domain_count_24h = stats.get("domain_count_24h", 0)
        campaign.domain_count_48h = stats.get("domain_count_48h", 0)
        campaign.domain_count_72h = stats.get("domain_count_72h", 0)
        campaign.growth_rate      = stats.get("growth_rate", 0.0)

        # Risk scores
        scores = _compute_campaign_risk(records, campaign_id)
        campaign.mean_infra_score   = scores.get("mean_infra_score")
        campaign.mean_lexical_score = scores.get("mean_lexical_score")
        campaign.risk_score         = scores.get("risk_score")

        campaigns.append(campaign)

    # Sort by size descending
    campaigns.sort(key=lambda c: -c.size)

    log.info(f"Campaign assignment complete. {len(campaigns)} campaigns.")
    return records, campaigns


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_campaign_report(campaigns: list[Campaign]) -> None:
    """Print human-readable campaign intelligence report."""
    print(f"\n{'='*65}")
    print("CAMPAIGN INTELLIGENCE REPORT")
    print(f"{'='*65}")
    print(f"Total campaigns : {len(campaigns)}")
    print(f"Total domains   : {sum(c.size for c in campaigns)}")

    for i, c in enumerate(campaigns[:10]):
        print(f"\n  Campaign {i+1}  [{c.campaign_id[:8]}...]")
        print(f"    Size          : {c.size} domains")
        print(f"    Clusters      : {c.cluster_ids}")
        print(f"    IPs           : {sorted(c.ips)}")
        print(f"    ASNs          : {sorted(c.asns)}")
        print(f"    NS            : {sorted(c.ns)}")
        print(f"    First seen    : {c.first_seen}")
        print(f"    Last seen     : {c.last_seen}")
        print(f"    Duration      : {c.duration_hours:.1f}h" if c.duration_hours else "    Duration      : N/A")
        print(f"    Growth rate   : {c.growth_rate:.2f} domains/hr")
        print(f"    24h / 48h / 72h : {c.domain_count_24h} / {c.domain_count_48h} / {c.domain_count_72h}")
        print(f"    Risk score    : {c.risk_score}")
        print(f"    Sample domains:")
        for d in c.domains[:4]:
            print(f"      → {d}")
        if c.size > 4:
            print(f"      ... +{c.size - 4} more")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    logging.basicConfig(level=logging.INFO)

    from mock_data import generate_mock_domains
    from clustering import cluster_domains

    # Generate + cluster
    records = generate_mock_domains(
        phishing_campaigns=4,
        domains_per_campaign=50,
        benign_domains=200,
    )
    records = cluster_domains(records)

    # Assign campaigns
    records, campaigns = assign_campaigns(records)

    # Report
    print_campaign_report(campaigns)

    # Verify: phishing campaigns should have 1-2 IPs, benign = many IPs
    print(f"\n{'='*65}")
    print("INFRA COHERENCE CHECK")
    print(f"{'='*65}")
    for c in campaigns:
        coherent = len(c.ips) <= 3
        tag = "PHISHING CAMPAIGN ✓" if coherent else "benign group"
        print(f"  [{c.campaign_id[:8]}]  size={c.size:>4}  IPs={len(c.ips):>3}  → {tag}")