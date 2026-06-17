import requests
import pandas as pd
import zipfile
import io
import os
import math
import logging
from urllib.parse import urlparse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Features that cannot be computed from this file's data alone.
# Each requires an external dependency not present here (see comments).
MISSING_FEATURE_COLUMNS = [
    "edit_distance",            # needs reference brand-name dictionary
    "char_substitution_count",  # needs reference brand-name dictionary
    "tld_risk_score",           # needs external TLD risk-scoring table/feed
    "brand_keyword_present",    # needs reference brand-keyword dictionary
    "lookalike_score",          # needs reference brand-name dictionary
    "issuer_is_letsencrypt",    # needs TLS certificate data (e.g. crt.sh / CT logs)
    "validity_days",            # needs TLS certificate data (notBefore/notAfter)
    "san_count",                # needs TLS certificate data (SAN list)
    "wildcard_present",         # needs TLS certificate data
    "cert_reuse_count",         # needs TLS certificate data across domains
    "hours_since_issuance",     # needs TLS certificate issuance timestamp
    "issuer_diversity_score",   # needs TLS certificate data aggregated across issuers
    "cert_transparency_log_count",  # needs Certificate Transparency log query
    "domain_age_hours",         # needs WHOIS/RDAP registration data
    "asn_rep_score",            # needs IP-to-ASN lookup + ASN reputation feed
    "historical_ip_count",      # needs passive DNS data
    "registrant_country_risk",  # needs WHOIS registrant country + risk mapping
    "registrar_risk_score",     # needs WHOIS registrar + risk mapping
    "ip_diversity",             # needs DNS resolution history
    "first_seen_days_ago",      # needs passive DNS / first-seen timestamp source
    "ns_degree",                # needs NS record lookups per domain
    "shared_ip_count",          # needs DNS resolution history + graph analysis
    "cert_reuse_partner_count",  # needs TLS certificate SAN cross-referencing
    "graph_component_size",     # needs shared-infra graph built from IP/cert/NS data
    "asn_domain_count",         # needs IP-to-ASN lookup + ASN-to-domain mapping
]


def shannon_entropy(s):
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def compute_lexical_features(domain):
    """Features computable from the domain string alone."""
    domain = domain or ""
    length = len(domain)
    digits = sum(ch.isdigit() for ch in domain)
    hyphens = domain.count("-")
    vowels = sum(ch in "aeiou" for ch in domain.lower())
    labels = domain.split(".")
    subdomain_depth = max(0, len(labels) - 2)

    max_run = 1 if length else 0
    current_run = 1
    for i in range(1, length):
        if domain[i] == domain[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    repetition_score = (max_run / length) if length else 0.0

    return {
        "domain_length": length,
        "hyphen_count": hyphens,
        "digit_ratio": (digits / length) if length else 0.0,
        "vowel_ratio": (vowels / length) if length else 0.0,
        "subdomain_depth": subdomain_depth,
        "entropy": shannon_entropy(domain),
        "repetition_score": repetition_score,
    }


def add_features(df):
    """Attach all required feature columns to df.

    Computable lexical features are filled in from the domain string.
    Features requiring external data sources (see MISSING_FEATURE_COLUMNS)
    are set to None rather than invented.
    """
    feature_rows = df["domain"].apply(compute_lexical_features)
    feature_df = pd.DataFrame(list(feature_rows), index=df.index)
    out = pd.concat([df, feature_df], axis=1)
    for col in MISSING_FEATURE_COLUMNS:
        out[col] = None
    return out

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "raw",
    "domains.csv"
)


def extract_domain(url):
    try:
        return urlparse(url).hostname
    except Exception:
        return None

def fetch_phishstats():
    log.info("Fetching PhishStats...")
    urls = [
        "https://phishstats.info/phish_score.csv",
        "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-domains-ACTIVE.txt",
        "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
    ]
    for url in urls:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            domains = []
            for line in r.text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                domain = extract_domain(line) or line.lower()
                if domain:
                    domains.append(domain.lower())
            if domains:
                log.info(f"PhishStats/fallback: {len(domains)} domains from {url}")
                return pd.DataFrame({
                    "domain": domains, "label": 1, "source": "phishstats"
                })
        except Exception as e:
            log.warning(f"PhishStats {url} failed: {e}")
    raise RuntimeError("All PhishStats sources failed")
def fetch_openphish():
    log.info("Fetching OpenPhish...")

    r = requests.get(
        "https://openphish.com/feed.txt",
        timeout=20
    )
    r.raise_for_status()

    domains = []

    for url in r.text.splitlines():
        domain = extract_domain(url.strip())

        if domain:
            domains.append(domain.lower())

    log.info(f"OpenPhish: {len(domains)} domains")

    return pd.DataFrame({
        "domain": domains,
        "label": 1,
        "source": "openphish"
    })


def fetch_urlhaus():
    log.info("Fetching URLHaus...")

    r = requests.get(
        "https://urlhaus.abuse.ch/downloads/csv_recent/",
        timeout=30
    )
    r.raise_for_status()

    lines = [
        line
        for line in r.text.splitlines()
        if not line.startswith("#") and line.strip()
    ]

    from io import StringIO

    df = pd.read_csv(
        StringIO("\n".join(lines)),
        on_bad_lines="skip"
    )

    url_column = None

    for col in df.columns:
        if "url" in col.lower():
            url_column = col
            break

    if url_column is None:
        raise ValueError(
            f"Could not locate URL column. Columns={list(df.columns)}"
        )

    domains = []

    for url in df[url_column].dropna():
        domain = extract_domain(str(url))

        if domain:
            domains.append(domain.lower())

    log.info(f"URLHaus: {len(domains)} domains")

    return pd.DataFrame({
        "domain": domains,
        "label": 1,
        "source": "urlhaus"
    })


def fetch_benign_domains(limit=50000):
    """
    Try Tranco first.
    Fall back to Cisco Umbrella.
    """

    sources = [
        (
            "Tranco",
            "https://tranco-list.eu/top-1m.csv.zip"
        ),
        (
            "Cisco Umbrella",
            "https://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip"
        )
    ]

    for source_name, url in sources:
        try:
            log.info(f"Fetching {source_name}...")

            r = requests.get(
                url,
                timeout=60
            )
            r.raise_for_status()

            z = zipfile.ZipFile(
                io.BytesIO(r.content)
            )

            filename = z.namelist()[0]

            with z.open(filename) as f:
                df = pd.read_csv(
                    f,
                    header=None,
                    names=["rank", "domain"]
                )

            df = df.head(limit)

            log.info(
                f"{source_name}: {len(df)} benign domains"
            )

            return pd.DataFrame({
                "domain": df["domain"].str.lower(),
                "label": 0,
                "source": source_name.lower()
            })

        except Exception as e:
            log.warning(
                f"{source_name} failed: {e}"
            )

    raise RuntimeError(
        "Could not download any benign domain feed."
    )

def build_dataset():
    from sklearn.utils import resample

    dfs = []

    for fn in [
        fetch_openphish,
        fetch_urlhaus,
        fetch_phishstats,
        fetch_benign_domains
    ]:
        try:
            dfs.append(fn())
        except Exception as e:
            log.warning(
                f"{fn.__name__} failed: {e}"
            )

    if not dfs:
        raise RuntimeError(
            "No datasets could be collected."
        )

    combined = pd.concat(
        dfs,
        ignore_index=True
    )

    combined.dropna(
        subset=["domain"],
        inplace=True
    )

    combined.drop_duplicates(
        subset=["domain"],
        inplace=True
    )

    combined = add_features(combined)

    # Save raw dataset
    raw_output = OUTPUT_PATH.replace(
        "domains.csv",
        "domains_raw.csv"
    )

    os.makedirs(
        os.path.dirname(raw_output),
        exist_ok=True
    )

    combined.to_csv(
        raw_output,
        index=False
    )

    phish_df = combined[
        combined["label"] == 1
    ]

    benign_df = combined[
        combined["label"] == 0
    ]

    print("\nRaw dataset:")
    print(combined["label"].value_counts())

    if len(phish_df) == 0:
        raise RuntimeError(
            "No phishing samples collected."
        )

    if len(benign_df) == 0:
        raise RuntimeError(
            "No benign samples collected."
        )

    TARGET_SIZE = min(
        10000,
        max(
            len(phish_df),
            len(benign_df)
        )
    )

    phish_balanced = resample(
        phish_df,
        replace=True,
        n_samples=TARGET_SIZE,
        random_state=42
    )

    benign_balanced = resample(
        benign_df,
        replace=(len(benign_df) < TARGET_SIZE),
        n_samples=TARGET_SIZE,
        random_state=42
    )

    combined_balanced = pd.concat(
        [
            phish_balanced,
            benign_balanced
        ],
        ignore_index=True
    )

    combined_balanced = combined_balanced.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    balanced_output = OUTPUT_PATH.replace(
        "domains.csv",
        "domains_balanced.csv"
    )

    combined_balanced.to_csv(
        balanced_output,
        index=False
    )

    log.info(
        f"Raw dataset saved -> {raw_output}"
    )

    log.info(
        f"Balanced dataset saved -> {balanced_output}"
    )

    log.info(
        f"Balanced phishing samples: {TARGET_SIZE}"
    )

    log.info(
        f"Balanced benign samples: {TARGET_SIZE}"
    )

    log.info(
        f"Balanced total: {len(combined_balanced)}"
    )

    print("\nBalanced dataset:")
    print(
        combined_balanced["label"]
        .value_counts()
    )
if __name__ == "__main__":
    build_dataset()