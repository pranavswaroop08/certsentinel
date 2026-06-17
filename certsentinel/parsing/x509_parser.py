# parsing/x509_parser.py

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class ParsedCert:
    """
    Normalised certificate record.
    Produced from either a live certstream message or a bare domain string.
    """

    # Identity
    domain: str
    all_domains: list[str] = field(default_factory=list)

    # Certificate metadata (populated from live certs; None for static mode)
    fingerprint_sha256: Optional[str] = None
    issuer_cn: Optional[str] = None
    issuer_o: Optional[str] = None
    subject_cn: Optional[str] = None
    not_before: Optional[datetime] = None
    not_after: Optional[datetime] = None
    validity_days: Optional[int] = None
    san_count: int = 0
    wildcard: bool = False

    # Derived
    tld: str = ""
    sld: str = ""          # second-level domain
    subdomain: str = ""
    domain_length: int = 0
    label_count: int = 0   # number of dot-separated labels

    # Source tag
    source: str = "static"   # "certstream" | "static"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        for k in ("not_before", "not_after"):
            if d[k] is not None:
                d[k] = d[k].isoformat()
        return d


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_WILDCARD_RE = re.compile(r"^\*\.")
_VALID_DOMAIN_RE = re.compile(
    r"^(?!\-)(?:[a-zA-Z0-9\-]{1,63}\.)+[a-zA-Z]{2,}$"
)

# Known CT log noise — drop these
_ALLOWLIST_PREFIXES = (
    "localhost",
    "*.localhost",
)


def _clean_domain(raw: str) -> Optional[str]:
    raw = raw.strip().lower()
    raw = _WILDCARD_RE.sub("", raw)   # strip leading *.
    if not raw:
        return None
    if raw in _ALLOWLIST_PREFIXES:
        return None
    if not _VALID_DOMAIN_RE.match(raw):
        return None
    return raw


def _split_domain(domain: str) -> tuple[str, str, str]:
    """
    Returns (subdomain, sld, tld).
    Handles simple cases; not a full PSL parser.
    """
    parts = domain.split(".")
    if len(parts) == 1:
        return ("", domain, "")
    if len(parts) == 2:
        return ("", parts[0], parts[1])
    # e.g. login.paypal.com → subdomain=login, sld=paypal, tld=com
    tld = parts[-1]
    sld = parts[-2]
    subdomain = ".".join(parts[:-2])
    return (subdomain, sld, tld)


def _parse_epoch(ts) -> Optional[datetime]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_certstream_message(message: dict) -> Optional[ParsedCert]:
    """
    Parse a raw certstream websocket message dict.
    Returns ParsedCert or None if the message should be dropped.
    """
    try:
        if message.get("message_type") != "certificate_update":
            return None

        data = message.get("data", {})
        leaf = data.get("leaf_cert", {})

        raw_domains: list[str] = leaf.get("all_domains", [])
        if not raw_domains:
            return None

        # Pick primary domain (first non-wildcard, shortest)
        cleaned = [_clean_domain(d) for d in raw_domains]
        cleaned = [d for d in cleaned if d]
        if not cleaned:
            return None

        primary = sorted(cleaned, key=len)[0]

        # Fingerprint
        fingerprint = leaf.get("fingerprint", None)
        if fingerprint:
            fingerprint = fingerprint.replace(":", "").lower()

        # Subject / Issuer
        subject = leaf.get("subject", {})
        issuer = leaf.get("issuer", {})

        # Validity
        validity = leaf.get("validity", {})
        not_before = _parse_epoch(validity.get("start"))
        not_after = _parse_epoch(validity.get("end"))
        validity_days: Optional[int] = None
        if not_before and not_after:
            validity_days = (not_after - not_before).days

        # Domain decomposition
        subdomain, sld, tld = _split_domain(primary)

        return ParsedCert(
            domain=primary,
            all_domains=cleaned,
            fingerprint_sha256=fingerprint,
            issuer_cn=issuer.get("CN"),
            issuer_o=issuer.get("O"),
            subject_cn=subject.get("CN"),
            not_before=not_before,
            not_after=not_after,
            validity_days=validity_days,
            san_count=len(cleaned),
            wildcard=any(_WILDCARD_RE.match(d) for d in raw_domains),
            tld=tld,
            sld=sld,
            subdomain=subdomain,
            domain_length=len(primary),
            label_count=primary.count(".") + 1,
            source="certstream",
        )

    except Exception as e:
        log.warning(f"parse_certstream_message failed: {e}")
        return None


def parse_domain_string(domain: str) -> Optional[ParsedCert]:
    """
    Lightweight parser for a bare domain string (static dataset mode).
    No cert metadata — only structural decomposition.
    """
    cleaned = _clean_domain(domain)
    if not cleaned:
        return None

    subdomain, sld, tld = _split_domain(cleaned)

    return ParsedCert(
        domain=cleaned,
        all_domains=[cleaned],
        san_count=1,
        wildcard=False,
        tld=tld,
        sld=sld,
        subdomain=subdomain,
        domain_length=len(cleaned),
        label_count=cleaned.count(".") + 1,
        source="static",
    )


def parse_csv_row(row: dict) -> Optional[ParsedCert]:
    """
    Parse a row from domains_balanced.csv.
    Row keys: domain, label, source
    """
    domain = row.get("domain", "")
    cert = parse_domain_string(str(domain))
    return cert

if __name__ == "__main__":
    
    tests = [
        "login.paypal.com",
        "paypa1-secure-login.xyz",
        "*.malicious.tk",
        "google.com",
        "verify.appleid.apple.com.phish.ru",
    ]
    for d in tests:
        result = parse_domain_string(d)
        if result:
            print(f"\n{d}")
            print(f"  sld={result.sld} tld={result.tld} subdomain='{result.subdomain}'")
            print(f"  length={result.domain_length} labels={result.label_count}")
        else:
            print(f"\n{d} → DROPPED")