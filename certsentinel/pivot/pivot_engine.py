from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from campaign.models import DomainRecord


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MAX_HOP_DEPTH    = 2      # max graph traversal depth from seed
PROPAGATION_DECAY = 0.6   # score decay per hop (score × decay^hops)
MIN_THREAT_SCORE  = 0.1   # minimum score to include in pivot result


# ---------------------------------------------------------------------------
# Pivot result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PivotResult:
    """
    Result of a pivot operation from a seed domain.
    """
    seed_domain:     str
    related_domains: list[str]         = field(default_factory=list)
    shared_infra:    dict              = field(default_factory=dict)
    threat_scores:   dict[str, float]  = field(default_factory=dict)
    hop_counts:      dict[str, int]    = field(default_factory=dict)
    graph_nodes:     int               = 0
    graph_edges:     int               = 0

    def to_dict(self) -> dict:
        return {
            "seed_domain":     self.seed_domain,
            "related_domains": self.related_domains,
            "shared_infra":    self.shared_infra,
            "threat_scores":   self.threat_scores,
            "hop_counts":      self.hop_counts,
            "graph_nodes":     self.graph_nodes,
            "graph_edges":     self.graph_edges,
        }


# ---------------------------------------------------------------------------
# Threat graph builder
# ---------------------------------------------------------------------------

class ThreatGraph:
    """
    Bipartite graph: domain nodes ↔ infra nodes (IP/ASN/NS).
    Edges = domain uses infra.
    Enables pivot: domain → IP → all domains on that IP.
    """

    def __init__(self) -> None:
        self.G = nx.Graph()

        # Reverse lookups
        self.ip_to_domains:  dict[str, set[str]] = defaultdict(set)
        self.asn_to_domains: dict[str, set[str]] = defaultdict(set)
        self.ns_to_domains:  dict[str, set[str]] = defaultdict(set)

        # Domain metadata
        self.domain_meta: dict[str, dict] = {}

    def add_record(self, record: DomainRecord) -> None:
        """Add a DomainRecord to the graph."""
        d = record.domain

        # Domain node
        self.G.add_node(d, node_type="domain",
                        infra_score=record.infra_score,
                        cluster_id=record.cluster_id,
                        campaign_id=record.campaign_id)

        self.domain_meta[d] = {
            "ip":          record.ip,
            "asn":         record.asn,
            "ns":          record.ns,
            "infra_score": record.infra_score,
            "campaign_id": record.campaign_id,
        }

        # IP node + edge
        if record.ip:
            ip_node = f"IP:{record.ip}"
            self.G.add_node(ip_node, node_type="ip")
            self.G.add_edge(d, ip_node, relation="resolves_to")
            self.ip_to_domains[record.ip].add(d)

        # ASN node + edge
        if record.asn:
            asn_node = f"ASN:{record.asn}"
            self.G.add_node(asn_node, node_type="asn")
            self.G.add_edge(d, asn_node, relation="hosted_in")
            self.asn_to_domains[record.asn].add(d)

        # NS node + edge
        if record.ns:
            ns_node = f"NS:{record.ns}"
            self.G.add_node(ns_node, node_type="ns")
            self.G.add_edge(d, ns_node, relation="uses_ns")
            self.ns_to_domains[record.ns].add(d)

    def build_from_records(self, records: list[DomainRecord]) -> None:
        """Populate graph from all records."""
        for r in records:
            self.add_record(r)
        log.info(
            f"Graph built: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges"
        )

    def get_infra(self, domain: str) -> dict:
        """Return IP/ASN/NS for a domain."""
        return self.domain_meta.get(domain, {})

    def domains_on_ip(self, ip: str) -> set[str]:
        return self.ip_to_domains.get(ip, set())

    def domains_on_asn(self, asn: str) -> set[str]:
        return self.asn_to_domains.get(asn, set())

    def domains_on_ns(self, ns: str) -> set[str]:
        return self.ns_to_domains.get(ns, set())


# ---------------------------------------------------------------------------
# Pivot engine
# ---------------------------------------------------------------------------

class PivotEngine:
    """
    Infrastructure Pivot Engine.

    Given seed domain → BFS traverse threat graph → score neighbors
    by hop distance + infra_score propagation.
    """

    def __init__(self, graph: ThreatGraph) -> None:
        self.graph = graph

    def pivot(
        self,
        seed_domain: str,
        max_hops: int = MAX_HOP_DEPTH,
        seed_score: float = 1.0,
    ) -> PivotResult:
        """
        Pivot from seed domain.

        Steps:
          1. Forward pivot: seed → IP/ASN/NS
          2. Reverse pivot: IP/ASN/NS → all related domains
          3. BFS expand up to max_hops
          4. Score each related domain by hop + propagation decay

        Args:
            seed_domain: Starting domain for pivot.
            max_hops:    Max BFS depth.
            seed_score:  Initial threat score (1.0 = known phishing).

        Returns:
            PivotResult with related domains + scores.
        """
        if seed_domain not in self.graph.G:
            log.warning(f"Seed domain not in graph: {seed_domain}")
            return PivotResult(seed_domain=seed_domain)

        result = PivotResult(seed_domain=seed_domain)
        visited_domains: set[str] = {seed_domain}
        queue: deque[tuple[str, int, float]] = deque()

        # Enqueue seed
        queue.append((seed_domain, 0, seed_score))

        while queue:
            domain, hop, score = queue.popleft()

            if hop > max_hops:
                continue

            meta = self.graph.get_infra(domain)

            # Forward pivot: collect related domains via shared infra
            related: set[str] = set()

            if meta.get("ip"):
                ip_domains = self.graph.domains_on_ip(meta["ip"])
                related.update(ip_domains)
                # Track shared infra
                ip_key = f"ip:{meta['ip']}"
                if ip_key not in result.shared_infra:
                    result.shared_infra[ip_key] = []
                result.shared_infra[ip_key] = list(ip_domains)

            if meta.get("asn"):
                asn_domains = self.graph.domains_on_asn(meta["asn"])
                related.update(asn_domains)
                asn_key = f"asn:{meta['asn']}"
                if asn_key not in result.shared_infra:
                    result.shared_infra[asn_key] = []
                result.shared_infra[asn_key] = list(asn_domains)

            if meta.get("ns"):
                ns_domains = self.graph.domains_on_ns(meta["ns"])
                related.update(ns_domains)
                ns_key = f"ns:{meta['ns']}"
                if ns_key not in result.shared_infra:
                    result.shared_infra[ns_key] = []
                result.shared_infra[ns_key] = list(ns_domains)

            # Score + enqueue unvisited neighbors. `score` already carries the
            # decay accumulated over the previous hops, so one more hop decays
            # it exactly once — giving the documented seed_score * decay^hops.
            # (Multiplying by decay**next_hop here compounded to
            # decay^(1+2+...+n) and under-weighted everything past hop 1.)
            next_hop  = hop + 1
            next_score = score * PROPAGATION_DECAY

            for neighbor in related:
                if neighbor == seed_domain:
                    continue

                if neighbor not in visited_domains:
                    visited_domains.add(neighbor)

                    if next_score >= MIN_THREAT_SCORE:
                        result.related_domains.append(neighbor)
                        result.threat_scores[neighbor] = round(next_score, 4)
                        result.hop_counts[neighbor]    = next_hop

                        if next_hop < max_hops:
                            queue.append((neighbor, next_hop, next_score))

                else:
                    # Already visited — update score if higher
                    existing = result.threat_scores.get(neighbor, 0)
                    if next_score > existing:
                        result.threat_scores[neighbor] = round(next_score, 4)
                        result.hop_counts[neighbor]    = next_hop

        result.graph_nodes = self.graph.G.number_of_nodes()
        result.graph_edges = self.graph.G.number_of_edges()

        log.info(
            f"Pivot [{seed_domain}] → "
            f"{len(result.related_domains)} related domains "
            f"(max_hops={max_hops})"
        )
        return result

    def correlate_campaigns(
        self,
        records: list[DomainRecord],
    ) -> dict[str, list[str]]:
        """
        Cross-campaign threat correlation.

        Find campaigns sharing any infra (IP/ASN/NS).
        Returns dict: campaign_id → [related campaign_ids]
        """
        campaign_infra: dict[str, set[str]] = defaultdict(set)

        for r in records:
            if not r.campaign_id:
                continue
            cid = r.campaign_id
            if r.ip:
                campaign_infra[cid].add(f"IP:{r.ip}")
            if r.asn:
                campaign_infra[cid].add(f"ASN:{r.asn}")
            if r.ns:
                campaign_infra[cid].add(f"NS:{r.ns}")

        # Find overlapping campaigns
        campaign_ids = list(campaign_infra.keys())
        correlations: dict[str, list[str]] = defaultdict(list)

        for i, cid_a in enumerate(campaign_ids):
            for cid_b in campaign_ids[i+1:]:
                overlap = campaign_infra[cid_a] & campaign_infra[cid_b]
                if overlap:
                    correlations[cid_a].append(cid_b)
                    correlations[cid_b].append(cid_a)
                    log.info(
                        f"Campaign correlation: "
                        f"{cid_a[:8]} ↔ {cid_b[:8]}  "
                        f"shared={overlap}"
                    )

        return dict(correlations)

    def rescore_records(
        self,
        records: list[DomainRecord],
        pivot_results: list[PivotResult],
    ) -> list[DomainRecord]:
        """
        Re-score DomainRecords using pivot threat propagation.

        If a domain appears in pivot results as a neighbor,
        boost its risk_score by the propagated threat score.

        Final risk = max(existing_risk, propagated_score)
        """
        # Build domain → max propagated score
        propagated: dict[str, float] = {}
        for pr in pivot_results:
            for domain, score in pr.threat_scores.items():
                existing = propagated.get(domain, 0.0)
                propagated[domain] = max(existing, score)

        updated = 0
        for r in records:
            if r.domain in propagated:
                prop_score = propagated[r.domain]
                existing   = r.risk_score or 0.0
                r.risk_score = round(max(existing, prop_score), 4)
                updated += 1

        log.info(f"Re-scored {updated} records via pivot propagation.")
        return records


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_pivot_report(result: PivotResult) -> None:
    print(f"\n{'='*60}")
    print(f"PIVOT REPORT: {result.seed_domain}")
    print(f"{'='*60}")
    print(f"Graph         : {result.graph_nodes} nodes, {result.graph_edges} edges")
    print(f"Related       : {len(result.related_domains)} domains")
    print(f"Shared infra  :")
    for k, v in result.shared_infra.items():
        print(f"  {k} → {len(v)} domains")

    print(f"\nTop related by threat score:")
    sorted_domains = sorted(
        result.threat_scores.items(),
        key=lambda x: -x[1]
    )
    for domain, score in sorted_domains[:10]:
        hop = result.hop_counts.get(domain, "?")
        print(f"  [{hop}hop]  {score:.4f}  {domain}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # report uses non-cp1252 glyphs

    logging.basicConfig(level=logging.INFO)

    from campaign.mock_data import generate_mock_domains
    from campaign.clustering import cluster_domains
    from campaign.campaign_module import assign_campaigns

    # Build pipeline
    records = generate_mock_domains(
        phishing_campaigns=4,
        domains_per_campaign=50,
        benign_domains=200,
    )
    records = cluster_domains(records)
    records, campaigns = assign_campaigns(records)

    # Build threat graph
    graph = ThreatGraph()
    graph.build_from_records(records)

    engine = PivotEngine(graph)

    # Pivot from known phishing seed
    seed = "confirm-paypal.top"
    result = engine.pivot(seed, max_hops=2, seed_score=1.0)
    print_pivot_report(result)

    # Cross-campaign correlation
    print(f"\n{'='*60}")
    print("CROSS-CAMPAIGN CORRELATION")
    print(f"{'='*60}")
    correlations = engine.correlate_campaigns(records)
    if correlations:
        for cid, related in correlations.items():
            print(f"  {cid[:8]} ↔ {[r[:8] for r in related]}")
    else:
        print("  No cross-campaign infra overlap detected.")

    # Re-score records
    pivot_results = [
        engine.pivot(c.domains[0], seed_score=1.0)
        for c in campaigns
        if c.domains
    ]
    records = engine.rescore_records(records, pivot_results)

    # Show rescored samples
    print(f"\n{'='*60}")
    print("RESCORED RECORDS (top 10 by risk_score)")
    print(f"{'='*60}")
    scored = [r for r in records if r.risk_score is not None]
    scored.sort(key=lambda r: -r.risk_score)
    for r in scored[:10]:
        print(f"  {r.risk_score:.4f}  {r.domain}")