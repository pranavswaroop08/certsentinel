# campaign/mock_data.py

"""
Synthetic phishing campaign data generator for CertSentinel.

Generates realistic DomainRecord objects that simulate:
  - Phishing campaigns targeting known brands
  - Shared infrastructure per campaign (IP, ASN, NS)
  - Temporal clustering (campaign domains appear close in time)
  - Typosquatting and keyword-injection patterns
  - Benign domains with random unrelated infrastructure

No external dependencies beyond Python standard library.
"""

from __future__ import annotations

import random
import ipaddress
from datetime import datetime, timedelta, timezone
from typing import Optional

from campaign.models import DomainRecord


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Brand definitions
# ---------------------------------------------------------------------------

BRANDS: dict[str, list[str]] = {
    "paypal":    ["paypal"],
    "amazon":    ["amazon", "amzn"],
    "microsoft": ["microsoft", "msft", "office365", "outlook"],
    "google":    ["google", "gmail", "goog"],
    "apple":     ["apple", "icloud", "itunes", "appleid"],
    "netflix":   ["netflix", "nflx"],
    "dhl":       ["dhl"],
    "chase":     ["chase", "jpmorganchase"],
}

# ---------------------------------------------------------------------------
# Phishing keyword pools
# ---------------------------------------------------------------------------

PHISHING_KEYWORDS: list[str] = [
    "login", "secure", "verify", "account", "update",
    "billing", "support", "signin", "auth", "confirm",
    "validate", "portal", "access", "service", "help",
    "reset", "recovery", "alert", "notification", "check",
]

# ---------------------------------------------------------------------------
# TLD pools
# ---------------------------------------------------------------------------

PHISHING_TLDS: list[str] = [
    "com", "net", "org", "xyz", "tk", "ml", "ga",
    "cf", "gq", "online", "site", "live", "club",
    "top", "shop", "store", "info", "biz",
]

BENIGN_TLDS: list[str] = [
    "com", "net", "org", "io", "co", "app", "dev",
]

# ---------------------------------------------------------------------------
# Benign domain word pools
# ---------------------------------------------------------------------------

BENIGN_WORDS_A: list[str] = [
    "my", "the", "best", "top", "daily", "fresh",
    "smart", "easy", "quick", "happy", "bright",
    "local", "urban", "classic", "modern",
]

BENIGN_WORDS_B: list[str] = [
    "travel", "recipe", "photo", "blog", "news",
    "tech", "garden", "fitness", "coffee", "book",
    "music", "art", "food", "style", "home",
]

BENIGN_WORDS_C: list[str] = [
    "hub", "zone", "spot", "world", "place",
    "daily", "guide", "tips", "club", "lab",
    "space", "base", "point", "corner", "desk",
]

# ---------------------------------------------------------------------------
# Typo substitution map
# ---------------------------------------------------------------------------

CHAR_SUBSTITUTIONS: dict[str, list[str]] = {
    "a": ["4", "@"],
    "e": ["3"],
    "i": ["1", "!"],
    "o": ["0"],
    "s": ["5", "$"],
    "l": ["1"],
    "g": ["9"],
    "t": ["7"],
}

# ---------------------------------------------------------------------------
# Infrastructure pools (realistic-looking but fake)
# ---------------------------------------------------------------------------

BULLETPROOF_ASNS: list[str] = [
    "AS1337", "AS9009", "AS20473", "AS14061",
    "AS8100", "AS4134", "AS7552", "AS16276",
]

BULLETPROOF_NS_ROOTS: list[str] = [
    "badhost", "freehost", "cheapns", "hostingpro",
    "nsfast", "quickdns", "hostzone", "dnsbulk",
]

BENIGN_ASNS: list[str] = [
    "AS15169",  # Google
    "AS16509",  # Amazon
    "AS8075",   # Microsoft
    "AS13335",  # Cloudflare
    "AS20940",  # Akamai
    "AS2914",   # NTT
    "AS3356",   # Lumen
]

BENIGN_NS: list[str] = [
    "ns1.cloudflare.com",
    "ns1.googledomains.com",
    "ns1.awsdns.com",
    "ns1.namecheap.com",
    "ns1.hover.com",
    "dns1.registrar-servers.com",
]


# ---------------------------------------------------------------------------
# Infrastructure generators
# ---------------------------------------------------------------------------

def _random_phishing_ip(rng: random.Random) -> str:
    """Generate a realistic-looking phishing IP (not RFC1918)."""
    # Use ranges commonly seen in bulletproof hosting
    octets = [
        rng.choice([45, 91, 93, 95, 185, 188, 194, 195]),
        rng.randint(1, 254),
        rng.randint(1, 254),
        rng.randint(1, 254),
    ]
    return ".".join(str(o) for o in octets)


def _random_benign_ip(rng: random.Random) -> str:
    """Generate a realistic-looking benign IP."""
    octets = [
        rng.choice([8, 34, 52, 104, 142, 151, 172, 216]),
        rng.randint(1, 254),
        rng.randint(1, 254),
        rng.randint(1, 254),
    ]
    return ".".join(str(o) for o in octets)


def _random_phishing_ns(rng: random.Random) -> str:
    """Generate a phishing nameserver."""
    root = rng.choice(BULLETPROOF_NS_ROOTS)
    num  = rng.randint(1, 4)
    tld  = rng.choice(["com", "net", "tk", "xyz"])
    return f"ns{num}.{root}.{tld}"


# ---------------------------------------------------------------------------
# Domain name generators
# ---------------------------------------------------------------------------

def _apply_typo(brand: str, rng: random.Random) -> str:
    """
    Apply 1-2 character substitutions to a brand name.
    e.g. paypal → paypa1, google → g00gle
    """
    result = list(brand)
    substituted = 0
    for i, ch in enumerate(result):
        if substituted >= 2:
            break
        if ch in CHAR_SUBSTITUTIONS and rng.random() < 0.6:
            result[i] = rng.choice(CHAR_SUBSTITUTIONS[ch])
            substituted += 1
    return "".join(result)


def _generate_phishing_domain(
    brand_key: str,
    rng: random.Random,
) -> str:
    """
    Generate a phishing domain for a given brand.

    Patterns used (randomly selected):
      1. typo-brand + keyword + tld    e.g. paypa1-login.com
      2. keyword + brand + tld         e.g. secure-paypal.xyz
      3. brand + keyword + tld         e.g. paypal-verify.net
      4. brand + keyword + keyword     e.g. paypal-secure-login.com
      5. typo-brand + tld              e.g. paypa1.com
    """
    brand_variants = BRANDS[brand_key]
    base_brand     = rng.choice(brand_variants)
    keyword1       = rng.choice(PHISHING_KEYWORDS)
    keyword2       = rng.choice(PHISHING_KEYWORDS)
    tld            = rng.choice(PHISHING_TLDS)
    typo_brand     = _apply_typo(base_brand, rng)

    pattern = rng.randint(1, 5)

    if pattern == 1:
        sld = f"{typo_brand}-{keyword1}"
    elif pattern == 2:
        sld = f"{keyword1}-{base_brand}"
    elif pattern == 3:
        sld = f"{base_brand}-{keyword1}"
    elif pattern == 4:
        sld = f"{base_brand}-{keyword1}-{keyword2}"
    else:
        sld = typo_brand

    return f"{sld}.{tld}"


def _generate_benign_domain(rng: random.Random) -> str:
    """
    Generate a realistic benign domain.
    e.g. mytravelblog.com, recipesdaily.net, photographyhub.org
    """
    pattern = rng.randint(1, 3)
    tld     = rng.choice(BENIGN_TLDS)

    if pattern == 1:
        # word + word + word
        sld = (
            rng.choice(BENIGN_WORDS_A)
            + rng.choice(BENIGN_WORDS_B)
            + rng.choice(BENIGN_WORDS_C)
        )
    elif pattern == 2:
        # word + word
        sld = rng.choice(BENIGN_WORDS_A) + rng.choice(BENIGN_WORDS_B)
    else:
        # word + word
        sld = rng.choice(BENIGN_WORDS_B) + rng.choice(BENIGN_WORDS_C)

    return f"{sld}.{tld}"


# ---------------------------------------------------------------------------
# Timestamp generators
# ---------------------------------------------------------------------------

def _campaign_timestamps(
    count: int,
    window_hours: int,
    rng: random.Random,
) -> list[datetime]:
    """
    Generate timestamps clustered within a short burst window.
    Simulates campaign infrastructure being registered rapidly.

    Most domains appear within a 2-6 hour burst, with a few stragglers.
    """
    now        = datetime.now(tz=timezone.utc)
    base_start = now - timedelta(hours=rng.randint(1, window_hours))
    burst_size = max(1, int(count * 0.8))

    timestamps = []

    # 80% of domains: tight burst (within 6 hours of base_start)
    for _ in range(burst_size):
        offset = timedelta(minutes=rng.randint(0, 360))
        timestamps.append(base_start + offset)

    # 20% of domains: stragglers (up to 24h later)
    for _ in range(count - burst_size):
        offset = timedelta(hours=rng.randint(6, 24))
        timestamps.append(base_start + offset)

    rng.shuffle(timestamps)
    return timestamps


def _benign_timestamp(window_hours: int, rng: random.Random) -> datetime:
    """Generate a uniformly random timestamp within the window."""
    now    = datetime.now(tz=timezone.utc)
    offset = timedelta(
        seconds=rng.randint(0, window_hours * 3600)
    )
    return now - offset


# ---------------------------------------------------------------------------
# Campaign infrastructure generator
# ---------------------------------------------------------------------------

def _generate_campaign_infra(rng: random.Random) -> dict:
    """
    Generate shared infrastructure for one phishing campaign.
    All domains in the campaign reuse these values.
    """
    return {
        "ip":  _random_phishing_ip(rng),
        "asn": rng.choice(BULLETPROOF_ASNS),
        "ns":  _random_phishing_ns(rng),
    }


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_mock_domains(
    phishing_campaigns: int = 4,
    domains_per_campaign: int = 50,
    benign_domains: int = 200,
    window_hours: int = 72,
    seed: int = RANDOM_SEED,
) -> list[DomainRecord]:
    """
    Generate a synthetic mix of phishing campaign domains and benign domains.

    Each phishing campaign:
      - Targets one brand
      - Shares a single IP, ASN, and nameserver across all its domains
      - Has timestamps clustered in a burst window

    Benign domains:
      - Random realistic names
      - Unrelated infrastructure per domain
      - Uniformly distributed timestamps

    Args:
        phishing_campaigns:  Number of distinct phishing campaigns to generate.
        domains_per_campaign: Number of domains per phishing campaign.
        benign_domains:      Number of benign domains to generate.
        window_hours:        Time window (hours) for timestamp generation.
        seed:                Random seed for reproducibility.

    Returns:
        Shuffled list of DomainRecord objects.
    """
    rng     = random.Random(seed)
    records = []

    # ------------------------------------------------------------------ #
    # Phishing campaigns
    # ------------------------------------------------------------------ #

    brand_keys      = list(BRANDS.keys())
    selected_brands = rng.sample(
        brand_keys,
        k=min(phishing_campaigns, len(brand_keys))
    )

    # If more campaigns than brands, allow repeats
    if phishing_campaigns > len(brand_keys):
        extras = [
            rng.choice(brand_keys)
            for _ in range(phishing_campaigns - len(brand_keys))
        ]
        selected_brands += extras

    for campaign_idx, brand_key in enumerate(selected_brands):
        infra      = _generate_campaign_infra(rng)
        timestamps = _campaign_timestamps(
            count=domains_per_campaign,
            window_hours=window_hours,
            rng=rng,
        )

        # Track used domains to avoid duplicates within campaign
        used_domains: set[str] = set()

        for i in range(domains_per_campaign):
            # Retry if collision
            for _ in range(10):
                domain = _generate_phishing_domain(brand_key, rng)
                if domain not in used_domains:
                    used_domains.add(domain)
                    break

            record = DomainRecord(
                domain=domain,
                ip=infra["ip"],
                asn=infra["asn"],
                ns=infra["ns"],
                timestamp=timestamps[i],
                # Scores populated later by model pipeline
                lexical_score=None,
                infra_score=None,
                char_embedding=None,
                cluster_id=None,
                campaign_id=None,
                risk_score=None,
            )
            records.append(record)

    # ------------------------------------------------------------------ #
    # Benign domains
    # ------------------------------------------------------------------ #

    used_benign: set[str] = set()

    for _ in range(benign_domains):
        for _ in range(10):
            domain = _generate_benign_domain(rng)
            if domain not in used_benign:
                used_benign.add(domain)
                break

        record = DomainRecord(
            domain=domain,
            ip=_random_benign_ip(rng),
            asn=rng.choice(BENIGN_ASNS),
            ns=rng.choice(BENIGN_NS),
            timestamp=_benign_timestamp(window_hours, rng),
            lexical_score=None,
            infra_score=None,
            char_embedding=None,
            cluster_id=None,
            campaign_id=None,
            risk_score=None,
        )
        records.append(record)

    # Shuffle so phishing and benign are interleaved
    rng.shuffle(records)
    return records


# ---------------------------------------------------------------------------
# Infrastructure summary helper
# ---------------------------------------------------------------------------

def summarise_campaigns(records: list[DomainRecord]) -> None:
    """
    Print a summary of campaign infrastructure groupings.
    Groups records by shared IP to show campaign structure.
    """
    from collections import defaultdict
    ip_groups: dict[str, list[str]] = defaultdict(list)

    for r in records:
        ip_groups[r.ip].append(r.domain)

    # Only show IPs with multiple domains (likely campaigns)
    campaign_ips = {
        ip: domains
        for ip, domains in ip_groups.items()
        if len(domains) > 1
    }

    print(f"\nInfrastructure groups (IPs shared by 2+ domains): {len(campaign_ips)}")
    for ip, domains in sorted(campaign_ips.items(), key=lambda x: -len(x[1])):
        print(f"\n  IP: {ip}  ({len(domains)} domains)")
        for d in domains[:5]:
            print(f"    → {d}")
        if len(domains) > 5:
            print(f"    ... and {len(domains) - 5} more")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating mock CertSentinel domain records...")
    print(f"Seed: {RANDOM_SEED}\n")

    records = generate_mock_domains(
        phishing_campaigns=4,
        domains_per_campaign=50,
        benign_domains=200,
    )

    phishing = [r for r in records if any(
        brand in r.domain
        or any(sub in r.domain for sub in variants)
        for brand, variants in BRANDS.items()
    )]

    total   = len(records)
    n_phish = 4 * 50
    n_benign = 200

    print(f"Total records    : {total}")
    print(f"Phishing domains : {n_phish}  (across 4 campaigns, 50 each)")
    print(f"Benign domains   : {n_benign}")

    print("\n--- Sample phishing records ---")
    phishing_records = [
        r for r in records
        if r.ip.startswith(("45.", "91.", "93.", "95.", "185.", "188.", "194.", "195."))
    ]
    for r in phishing_records[:5]:
        print(f"  {r.domain:<45} ip={r.ip}  asn={r.asn}  ns={r.ns}")
        print(f"  {'':45} ts={r.timestamp.strftime('%Y-%m-%d %H:%M UTC')}")

    print("\n--- Sample benign records ---")
    benign_records = [
        r for r in records
        if r.asn in BENIGN_ASNS
    ]
    for r in benign_records[:5]:
        print(f"  {r.domain:<45} ip={r.ip}  asn={r.asn}")

    summarise_campaigns(records)

    print("\n--- DomainRecord field check ---")
    sample = phishing_records[0]
    print(f"  is_scored()            : {sample.is_scored()}")
    print(f"  is_clustered()         : {sample.is_clustered()}")
    print(f"  is_campaign_assigned() : {sample.is_campaign_assigned()}")
    print(f"  to_dict() keys         : {list(sample.to_dict().keys())}")