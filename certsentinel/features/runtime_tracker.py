"""
runtime_tracker.py — Runtime graph and enrichment data structures for live CT collection.
Maintains domain→IP, ASN→domain, cert→domain mappings for graph-derived features.
Includes union-find for graph component size tracking.
"""

from collections import defaultdict
from datetime import datetime, timezone
import os
import sqlite3
import threading
from typing import Optional, Dict


class UnionFind:
    """Union-Find (Disjoint Set Union) for tracking graph component sizes."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}
        self.size: Dict[str, int] = {}
        self.lock = threading.Lock()

    def find(self, x: str) -> str:
        """Find root with path compression."""
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            self.size[x] = 1
            return x

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str):
        """Union by rank."""
        with self.lock:
            root_x = self.find(x)
            root_y = self.find(y)

            if root_x == root_y:
                return

            # Union by rank
            if self.rank[root_x] < self.rank[root_y]:
                self.parent[root_x] = root_y
                self.size[root_y] += self.size[root_x]
            elif self.rank[root_x] > self.rank[root_y]:
                self.parent[root_y] = root_x
                self.size[root_x] += self.size[root_y]
            else:
                self.parent[root_y] = root_x
                self.size[root_x] += self.size[root_y]
                self.rank[root_x] += 1

    def get_size(self, x: str) -> int:
        """Get component size for element x."""
        with self.lock:
            root = self.find(x)
            return self.size[root]


class RuntimeTracker:
    """Thread-safe runtime tracker for graph and enrichment features."""

    def __init__(self, persist_path: Optional[str] = None):
        self.lock = threading.Lock()

        # Graph structures
        self.cert_to_domains = defaultdict(set)      # cert_serial → {domains}
        self.domain_to_ips = defaultdict(set)        # domain → {IPs}
        self.ip_to_domains = defaultdict(set)        # IP → {domains}
        self.asn_to_domains = defaultdict(set)       # ASN → {domains}
        self.ns_to_domains = defaultdict(set)        # nameserver → {domains}
        self.domain_first_seen = {}                  # domain → timestamp (warm cache)
        self.issuer_counts = defaultdict(int)        # issuer_cn → count
        self.cert_log_count = defaultdict(set)       # cert_serial → {log_names}

        # Union-Find for graph component tracking
        self.uf = UnionFind()

        # Enrichment cache
        self.domain_whois = {}                        # domain → whois_data
        self.domain_dns = {}                          # domain → dns_data

        # Cross-run persistence for first_seen so first_seen_days_ago becomes
        # meaningful instead of always ~0. The in-memory dict above is warmed
        # from this store on startup.
        self._db = None
        self._init_persistence(persist_path)

    def _init_persistence(self, persist_path: Optional[str]):
        """Open (or create) the sqlite first_seen store and warm the cache."""
        try:
            if persist_path is None:
                base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                persist_path = os.path.join(base, "data", "first_seen.db")
            os.makedirs(os.path.dirname(persist_path), exist_ok=True)
            # check_same_thread=False: the singleton is shared across poll
            # threads; all access is serialised under self.lock.
            self._db = sqlite3.connect(persist_path, check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS first_seen ("
                "domain TEXT PRIMARY KEY, ts TEXT NOT NULL)"
            )
            self._db.commit()
            # Warm the in-memory cache from prior runs.
            for domain, ts in self._db.execute("SELECT domain, ts FROM first_seen"):
                dt = self._parse_ts(ts)
                if dt is not None:
                    self.domain_first_seen[domain] = dt
        except Exception:
            # Persistence is best-effort; fall back to in-memory only.
            self._db = None

    @staticmethod
    def _parse_ts(ts: str) -> Optional[datetime]:
        try:
            dt = datetime.fromisoformat(ts)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None

    def record_cert(self, domain: str, cert_serial: str, issuer_cn: str, log_name: str):
        """
        Record certificate association AND union the domain with its
        certificate node in the component graph.

        Previously the union only happened in record_cert_domain(), which was
        never called on the live path — so graph_component_size was built from
        IP/NS edges alone and undercounted certificate-connected clusters
        (e.g. many domains packed into one SAN list). Unioning here means every
        domain sharing a cert_serial lands in the same component.
        """
        with self.lock:
            self.cert_to_domains[cert_serial].add(domain)
            self.issuer_counts[issuer_cn] += 1
            self.cert_log_count[cert_serial].add(log_name)
            # Certificate edge participates in union-find.
            self.uf.union(f"domain:{domain}", f"cert:{cert_serial}")

    def record_first_seen(self, domain: str):
        """
        Record first observation of a domain, persisting it across runs.

        Must be called AFTER first_seen_days_ago has been read for this domain
        in a given run: on the very first sighting the feature is an honest
        -1 (unknown), and only on a later run — once this row exists on disk —
        does the domain report a real age.
        """
        with self.lock:
            if domain in self.domain_first_seen:
                return
            now = datetime.now(timezone.utc)
            self.domain_first_seen[domain] = now
            if self._db is not None:
                try:
                    self._db.execute(
                        "INSERT OR IGNORE INTO first_seen(domain, ts) VALUES(?, ?)",
                        (domain, now.isoformat()),
                    )
                    self._db.commit()
                except Exception:
                    pass

    def record_ip(self, domain: str, ip: str):
        """Record domain→IP mapping and update graph component."""
        with self.lock:
            self.domain_to_ips[domain].add(ip)
            self.ip_to_domains[ip].add(domain)
            # Union domain with IP in component graph
            self.uf.union(f"domain:{domain}", f"ip:{ip}")

    def record_asn(self, domain: str, asn: int):
        """Record domain→ASN mapping."""
        with self.lock:
            self.asn_to_domains[asn].add(domain)

    def record_ns(self, domain: str, ns: str):
        """Record domain→nameserver mapping and update graph component."""
        with self.lock:
            self.ns_to_domains[ns].add(domain)
            # Union domain with nameserver in component graph
            self.uf.union(f"domain:{domain}", f"ns:{ns}")

    def record_cert_domain(self, cert_serial: str, domain: str):
        """Record cert→domain mapping and update graph component."""
        with self.lock:
            self.cert_to_domains[cert_serial].add(domain)
            # Union domain with certificate in component graph
            self.uf.union(f"domain:{domain}", f"cert:{cert_serial}")

    def get_cert_reuse_count(self, cert_serial: str) -> int:
        """Get number of domains sharing this certificate."""
        with self.lock:
            return len(self.cert_to_domains.get(cert_serial, set()))

    def get_cert_reuse_partners(self, domain: str, cert_serial: str) -> int:
        """Get number of OTHER domains sharing this cert (exclude current domain)."""
        with self.lock:
            domains = self.cert_to_domains.get(cert_serial, set())
            return max(0, len(domains) - 1)

    def get_shared_ip_count(self, domain: str) -> int:
        """Get count of domains sharing IPs with this domain."""
        with self.lock:
            ips = self.domain_to_ips.get(domain, set())
            shared = set()
            for ip in ips:
                shared.update(self.ip_to_domains.get(ip, set()))
            shared.discard(domain)
            return len(shared)

    def get_ip_diversity(self, domain: str) -> int:
        """Get number of unique IPs observed for this domain."""
        with self.lock:
            return len(self.domain_to_ips.get(domain, set()))

    def get_historical_ip_count(self, domain: str) -> int:
        """Alias for ip_diversity (same concept for live collection)."""
        return self.get_ip_diversity(domain)

    def get_ns_degree(self, domain: str, nameservers: list) -> int:
        """Get total domains sharing nameservers with this domain."""
        with self.lock:
            shared = set()
            for ns in nameservers:
                shared.update(self.ns_to_domains.get(ns, set()))
            shared.discard(domain)
            return len(shared)

    def get_asn_domain_count(self, asn: Optional[int]) -> int:
        """Get number of domains observed in this ASN."""
        if asn is None:
            return 0
        with self.lock:
            return len(self.asn_to_domains.get(asn, set()))

    def get_issuer_diversity_score(self) -> float:
        """Calculate Shannon entropy of issuer distribution (0-1 normalized)."""
        import math
        with self.lock:
            if not self.issuer_counts:
                return 0.0
            total = sum(self.issuer_counts.values())
            if total == 0:
                return 0.0
            entropy = 0.0
            for count in self.issuer_counts.values():
                if count > 0:
                    p = count / total
                    entropy -= p * math.log2(p)
            # Normalize: max entropy = log2(n_issuers)
            max_entropy = math.log2(len(self.issuer_counts)) if len(self.issuer_counts) > 1 else 1.0
            return min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.0

    def get_first_seen_days_ago(self, domain: str) -> float:
        """Get days since first observation, or -1 if unknown."""
        with self.lock:
            if domain not in self.domain_first_seen:
                return -1.0
            delta = datetime.now(timezone.utc) - self.domain_first_seen[domain]
            return delta.total_seconds() / 86400.0

    # Note: This is no longer wired into FeatureVector (deprecated).
    def get_ct_log_count(self, cert_serial: str) -> int:
        """Get number of CT logs that reported this certificate."""
        with self.lock:
            return len(self.cert_log_count.get(cert_serial, set()))

    def get_graph_component_size(self, domain: str) -> int:
        """Get size of the graph component containing this domain."""
        return self.uf.get_size(f"domain:{domain}")


# Global singleton instance
_tracker = RuntimeTracker()

def get_tracker() -> RuntimeTracker:
    """Get the global runtime tracker instance."""
    return _tracker
