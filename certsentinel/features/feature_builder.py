# features/feature_builder.py

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# TLD risk table  (0.0 = low risk, 1.0 = high risk)
# Source: APWG eCrime + Spamhaus TLD abuse data
# ---------------------------------------------------------------------------

TLD_RISK: dict[str, float] = {
    # High-risk
    "tk": 1.0, "ml": 1.0, "ga": 1.0, "cf": 1.0, "gq": 1.0,
    "pw": 1.0, "xyz": 0.9, "top": 0.9, "club": 0.85, "online": 0.85,
    "site": 0.85, "icu": 0.85, "live": 0.8, "shop": 0.8, "store": 0.8,
    "info": 0.75, "biz": 0.75, "mobi": 0.75, "ru": 0.7, "cn": 0.65,
    # Medium-risk
    "net": 0.4, "org": 0.35, "co": 0.4,
    # Low-risk
    "com": 0.15, "edu": 0.05, "gov": 0.01, "mil": 0.01,
    "uk": 0.1, "de": 0.1, "fr": 0.1, "jp": 0.1, "au": 0.1,
    "io": 0.3, "app": 0.2, "dev": 0.2,
}

# ---------------------------------------------------------------------------
# Registrar risk (0.0 = reputable, 1.0 = bulk-phishing registrar)
# ---------------------------------------------------------------------------

REGISTRAR_RISK: dict[str, float] = {
    "namecheap":    0.6,
    "namesilo":     0.5,
    "reg.ru":       0.7,
    "nicenic":      0.75,
    "eranet":       0.8,
    "alibaba":      0.5,
    "godaddy":      0.2,
    "cloudflare":   0.1,
    "markmonitor":  0.0,
    "csr":          0.0,
}

# ---------------------------------------------------------------------------
# Country risk
# ---------------------------------------------------------------------------

COUNTRY_RISK: dict[str, float] = {
    "CN": 0.7, "RU": 0.75, "UA": 0.5, "NG": 0.65,
    "BR": 0.4, "IN": 0.3, "US": 0.1, "GB": 0.1,
    "DE": 0.1, "FR": 0.1, "AU": 0.1,
}

# ---------------------------------------------------------------------------
# Brand keyword list (top targeted brands)
# ---------------------------------------------------------------------------

BRAND_KEYWORDS: list[str] = [
    "paypal", "amazon", "google", "microsoft", "apple", "netflix",
    "facebook", "instagram", "twitter", "linkedin", "dropbox",
    "bankofamerica", "chase", "wellsfargo", "citibank", "hsbc",
    "dhl", "fedex", "ups", "usps", "docusign", "zoom", "office365",
    "outlook", "onedrive", "sharepoint", "icloud", "itunes",
    "ebay", "walmart", "bestbuy", "target", "coinbase", "binance",
    "metamask", "blockchain", "crypto", "nft", "defi",
]

# ---------------------------------------------------------------------------
# Phishing lure keywords (common in malicious subdomains/domains)
# ---------------------------------------------------------------------------

SUSPICIOUS_KEYWORDS: list[str] = [
    "secure", "verify", "login", "account", "update",
    "confirm", "signin", "webscr", "wallet",
]

# ---------------------------------------------------------------------------
# Char substitution patterns (typosquat signals)
# ---------------------------------------------------------------------------

_SUBSTITUTIONS: list[tuple[str, str]] = [
    ("0", "o"), ("1", "l"), ("1", "i"), ("5", "s"),
    ("3", "e"), ("4", "a"), ("@", "a"), ("rn", "m"),
    ("vv", "w"), ("cl", "d"), ("cj", "g"),
]

# ---------------------------------------------------------------------------
# Unicode confusable detection
# ---------------------------------------------------------------------------
# NOTE: a `_has_homograph()` helper lived here but was never wired into any
# feature (dead since the FeatureVector schema settled), and its script test
# included "LATIN SMALL LETTER", which matches every accented Latin character
# (é, ü, ñ) — it would have fired on ordinary non-English domains. Unicode
# homograph signal is carried instead by the char-transformer's [UNI] token
# (models/tokenizer.py), which is evaluated in RESULTS.md §6, and by the
# ASCII-shape confusables in `homograph_confusable_count` below. Removed
# 2026-07-16; do not reintroduce without an evaluation.

# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------

@dataclass
class FeatureVector:
    """
    38-feature vector per domain.
    Lexical (21) + Cert metadata (7) + Infra/enrichment (5) + Graph (5)

    This is the ON-DISK schema (live collector CSVs, campaign layer, analyst
    review). Models consume routed subsets of it — see ml.feature_contract:
      * Model A (supervised XGBoost): the 10 threat-intel features
      * Model B (unsupervised anomaly): the 10 raw cert/graph features
      * Char-transformer side features: the 9 pattern statistics
    """

    # --- Lexical (21) ---
    edit_distance: float = 0.0           # Levenshtein to nearest brand
    char_substitution_count: int = 0     # leetspeak swaps (0,1,3,4,5,7,@,$)
    entropy: float = 0.0                 # Shannon entropy
    digit_ratio: float = 0.0             # digits / total chars
    subdomain_depth: int = 0             # number of labels - 2
    tld_risk_score: float = 0.0          # from TLD_RISK table
    domain_length: int = 0               # total char count
    hyphen_count: int = 0                # hyphens in domain
    brand_keyword_present: bool = False  # known brand substring
    brand_in_subdomain: bool = False     # brand token in subdomain label, not SLD
    vowel_ratio: float = 0.0             # vowels / total chars
    repetition_score: float = 0.0        # bigram repetition
    suspicious_keyword_count: int = 0    # count of phishing-lure tokens
    brand_edit_combo: float = 0.0        # near-brand-typo AND risky-TLD composite
    subdomain_entropy: float = 0.0       # entropy of subdomain labels only
    max_consonant_run: int = 0           # longest consecutive-consonant run
    tld_category: int = 5                # TLD class bucket (0 cc .. 5 unknown)
    brand_edit_min_normalized: float = 1.0  # edit_distance / len(nearest brand)
    homograph_confusable_count: int = 0  # ASCII shape confusables (rn, vv, cl…)
    registrable_domain_in_wordlist: bool = False  # SLD is an English word
    digit_letter_transitions: int = 0    # digit<->letter boundaries (DGA tell)

    # --- Certificate metadata (7) ---
    issuer_is_letsencrypt: bool = False
    validity_days: int = 0
    san_count: int = 0                   # SAN-list size (cert-packing signal)
    wildcard_present: bool = False
    free_cert_risk_combo: bool = False   # free cert + wildcard + risky TLD combo
    hours_since_issuance: float = 0.0   # 0.0 = just issued
    issuer_diversity_score: float = 0.0  # populated later


    # --- Infrastructure / enrichment (5) ---
    domain_age_hours: float = -1.0       # -1 = unknown
    asn: Optional[int] = None            # Exposed ASN (no reputation fabrication)
    current_ip_count: int = 0            # Current DNS A record count (not historical)
    registrant_country_risk: float = 0.0
    registrar_risk_score: float = 0.0

    # --- Graph-derived (5) ---
    ns_degree: int = 0
    shared_ip_count: int = 0
    cert_reuse_partner_count: int = 0
    graph_component_size: int = 1
    asn_domain_count: int = 0

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        # Convert bools to int for XGBoost
        for k, v in d.items():
            if isinstance(v, bool):
                d[k] = int(v)
        return d

    def to_list(self) -> list:
        return list(self.to_dict().values())

    @staticmethod
    def feature_names() -> list[str]:
        return list(FeatureVector(domain_length=0).__dict__.keys())


# ---------------------------------------------------------------------------
# Core lexical feature functions
# ---------------------------------------------------------------------------

def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return -sum((f / n) * math.log2(f / n) for f in freq.values())


def _char_substitution_count(domain: str) -> int:
    count = 0
    for fake, real in _SUBSTITUTIONS:
        count += domain.count(fake)
    return count


def _levenshtein(a: str, b: str) -> int:
    """Pure-Python Levenshtein distance (fallback if library missing)."""
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1,
                            curr[j] + 1,
                            prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]

def _nearest_brand_distance(domain: str) -> tuple[float, str]:
    """Return (min_edit_distance, nearest_brand)."""
    parts = domain.split(".")
    # SLD = second to last label
    sld = parts[-2] if len(parts) >= 2 else parts[0]
    # Also check each hyphen-separated token inside SLD
    tokens = [sld] + sld.split("-")

    best_dist = float("inf")
    best_brand = ""
    for token in tokens:
        for brand in BRAND_KEYWORDS:
            try:
                import Levenshtein
                d = Levenshtein.distance(token, brand)
            except ImportError:
                d = _levenshtein(token, brand)
            if d < best_dist:
                best_dist = d
                best_brand = brand
    return float(best_dist), best_brand


def _repetition_score(domain: str) -> float:
    """Bigram repetition: fraction of repeated bigrams."""
    clean = domain.replace(".", "").replace("-", "")
    if len(clean) < 2:
        return 0.0
    bigrams = [clean[i:i+2] for i in range(len(clean) - 1)]
    if not bigrams:
        return 0.0
    unique = len(set(bigrams))
    return 1.0 - (unique / len(bigrams))


def _vowel_ratio(domain: str) -> float:
    clean = domain.replace(".", "").replace("-", "")
    if not clean:
        return 0.0
    vowels = sum(1 for c in clean if c in "aeiou")
    return vowels / len(clean)


def _contains_with_boundary(s: str, token: str) -> bool:
    """Substring match that rejects accidental hits inside unrelated words.

    Plain `token in s` fired on interior fragments ("login" in blogindex.com,
    "defi" in shopdefine.com) — measured false positives. A match counts only
    if BOTH of these hold:

      1. At least one side of the match is a non-letter boundary (string
         edge, dot, hyphen, digit). Keeps concatenations like
         paypalsecure.com ("paypal" starts the label, "secure" ends it)
         while dropping fragments buried mid-word on both sides.
      2. The maximal alphabetic run containing the match is NOT itself a
         dictionary word substantially longer (>= 2 chars) than the token —
         "chase" inside "purchase" is the word purchase, not the brand;
         but "accounts"/"updates" (inflections of the lure itself) still fire.
    """
    words = _get_wordlist()
    start = s.find(token)
    while start != -1:
        end = start + len(token)
        left_ok = start == 0 or not s[start - 1].isalpha()
        right_ok = end == len(s) or not s[end].isalpha()
        if left_ok or right_ok:
            lo, hi = start, end
            while lo > 0 and s[lo - 1].isalpha():
                lo -= 1
            while hi < len(s) and s[hi].isalpha():
                hi += 1
            run = s[lo:hi]
            if not (run != token and len(run) >= len(token) + 2 and run in words):
                return True
        start = s.find(token, start + 1)
    return False


def _brand_in_subdomain(labels: list[str]) -> bool:
    """True if a brand token appears in a subdomain label, not the
    registrable domain itself (e.g. paypal.secure-x.com fires;
    paypal.com does not — brand_keyword_present already covers that case)."""
    if len(labels) < 3:
        return False
    sub = ".".join(labels[:-2])
    return any(_contains_with_boundary(sub, b) for b in BRAND_KEYWORDS)


def _suspicious_keyword_count(domain: str) -> int:
    """Count of phishing-lure tokens present in the domain string."""
    return sum(_contains_with_boundary(domain, kw) for kw in SUSPICIOUS_KEYWORDS)


def _brand_edit_combo(edit_distance: float, tld_risk_score: float) -> float:
    """Composite typosquat signal: fires only when the domain is both
    close to a known brand (edit_distance <= 3) AND sits on a risky TLD.
    Gives trees a single clean split instead of two separate weak ones."""
    if edit_distance <= 3.0 and tld_risk_score >= 0.7:
        return (4.0 - edit_distance) * tld_risk_score
    return 0.0


def _subdomain_entropy(labels: list[str]) -> float:
    """Shannon entropy computed on the subdomain labels only (excludes
    SLD + TLD), so a randomly-generated subdomain prefix isn't diluted
    by the legitimate registrable part of the domain."""
    if len(labels) < 3:
        return 0.0
    sub = "".join(labels[:-2])
    return _shannon_entropy(sub)


def _max_consonant_run(s: str) -> int:
    """Longest run of consecutive consonants — catches DGA/random-string
    domains that natural brand/dictionary names don't produce."""
    vowels = set("aeiou")
    best = cur = 0
    for ch in s:
        if ch.isalpha() and ch not in vowels:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _free_cert_risk_combo(is_letsencrypt: bool, wildcard: bool, tld_risk_score: float) -> bool:
    """Free cert + wildcard + risky TLD combo — common phishing-kit
    fingerprint (fast, no-cost cert issuance on throwaway domains)."""
    return bool(is_letsencrypt and wildcard and tld_risk_score >= 0.7)


# ---------------------------------------------------------------------------
# Model A ("threat-intelligence") features
# ---------------------------------------------------------------------------
# These 10 features are the ONLY inputs to the supervised Stage 4B classifier.
# Every one encodes external knowledge (curated lists / tables) that a
# character-level transformer cannot derive from raw characters alone, so
# Model A and the transformer read disjoint inputs and produce decorrelated
# signals for Stage 7 fusion. All are pure functions of the domain string and
# are therefore reproducible bit-for-bit in both the labelled corpus and the
# live CT stream. `build_model_a_features` is the single entry point shared by
# offline training-set construction and live inference.

# TLD category buckets (ordinal code, higher = higher abuse propensity).
_TLD_FREE = {"tk", "ml", "ga", "cf", "gq", "pw"}
_TLD_NEW_GTLD_HIGH = {
    "xyz", "top", "club", "online", "site", "icu", "live", "shop", "store",
    "info", "biz", "mobi",
}
_TLD_NEW_GTLD_LOW = {"io", "app", "dev", "co"}
_TLD_LEGACY_GTLD = {"com", "net", "org", "edu", "gov", "mil"}
# ccTLDs are matched by "2-letter and not a known gTLD" rather than enumerated.


def _tld_category(tld: str) -> int:
    """Bucket a TLD by class: 0 ccTLD, 1 legacy gTLD, 2 new gTLD (low-risk),
    3 new gTLD (high-risk), 4 free, 5 other/unknown."""
    t = tld.lower()
    if t in _TLD_FREE:
        return 4
    if t in _TLD_NEW_GTLD_HIGH:
        return 3
    if t in _TLD_NEW_GTLD_LOW:
        return 2
    if t in _TLD_LEGACY_GTLD:
        return 1
    if len(t) == 2 and t.isalpha():
        return 0  # country-code TLD
    return 5


# Leetspeak single-character substitutions (digit/symbol -> letter). Kept
# distinct from `homograph_confusable_count` (multi-character shape confusables)
# so the two features carry non-overlapping signal.
_LEET_CHARS = set("013457@$")

# Multi-character ASCII shape confusables (e.g. "rn" reads as "m").
_CONFUSABLE_MULTIGRAPHS = ["rn", "vv", "cl", "cj", "vy", "nn", "ii"]


def _leet_substitution_count(s: str) -> int:
    return sum(s.count(c) for c in _LEET_CHARS)


def _homograph_confusable_count(s: str) -> int:
    return sum(s.count(mg) for mg in _CONFUSABLE_MULTIGRAPHS)


def _brand_edit_min_normalized(edit_distance: float, nearest_brand: str) -> float:
    """edit_distance normalised by the nearest brand's length, so a 1-edit
    typosquat of a long brand ("paypa1" vs "paypal") scores much lower
    (closer) than a 1-edit difference from a short unrelated token."""
    denom = max(len(nearest_brand), 1)
    return float(edit_distance) / denom


# Lazily-loaded English wordlist for `registrable_domain_in_wordlist`.
_WORDLIST: Optional[set] = None
_WORDLIST_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "wordlists", "words_alpha.txt",
)


def _get_wordlist() -> set:
    global _WORDLIST
    if _WORDLIST is None:
        words: set = set()
        try:
            with open(_WORDLIST_PATH, "r", encoding="utf-8") as fh:
                for line in fh:
                    w = line.strip().lower()
                    if len(w) >= 3:  # drop trivial 1-2 letter matches
                        words.add(w)
        except OSError:
            pass  # feature degrades to 0 if the asset is missing
        _WORDLIST = words
    return _WORDLIST


def _registrable_domain_in_wordlist(labels: list[str]) -> bool:
    """True if the SLD (or any of its hyphen-delimited tokens) is a dictionary
    word — legitimate registrable names are frequently real words, while
    typosquats/DGA output usually are not."""
    sld = labels[-2] if len(labels) >= 2 else (labels[0] if labels else "")
    words = _get_wordlist()
    if not words:
        return False
    for token in [sld] + sld.split("-"):
        if len(token) >= 3 and token in words:
            return True
    return False


def build_model_a_features(domain: str) -> dict:
    """Compute the 10 Model A threat-intelligence features for a domain.

    Shared by ml/build_model_a_dataset.py (training) and the live inference
    path so the two can never drift. Returns a dict keyed by the exact names
    in ml.feature_contract.MODEL_A_FEATURES.
    """
    clean = str(domain).lower().strip()
    labels = clean.split(".")
    tld = labels[-1] if labels else ""

    edit_dist, nearest_brand = _nearest_brand_distance(clean)

    return {
        "tld_risk_score": TLD_RISK.get(tld, 0.3),
        "tld_category": _tld_category(tld),
        "brand_keyword_present": int(any(_contains_with_boundary(clean, b) for b in BRAND_KEYWORDS)),
        "brand_in_subdomain": int(_brand_in_subdomain(labels)),
        "edit_distance": float(edit_dist),
        "brand_edit_min_normalized": _brand_edit_min_normalized(edit_dist, nearest_brand),
        "char_substitution_count": _leet_substitution_count(clean),
        "homograph_confusable_count": _homograph_confusable_count(clean),
        "suspicious_keyword_count": _suspicious_keyword_count(clean),
        "registrable_domain_in_wordlist": int(_registrable_domain_in_wordlist(labels)),
    }


# ---------------------------------------------------------------------------
# Char-transformer side features (pattern statistics)
# ---------------------------------------------------------------------------
# These 9 features are pattern statistics a character-level model can in
# principle learn from raw characters — they are provided to the transformer
# as side features concatenated to its [CLS] embedding, NOT to Model A (that
# would duplicate signal across the two models and hurt Stage 7 fusion).
# Shared by the on-disk FeatureVector and the transformer data path.

def _digit_letter_transitions(s: str) -> int:
    """Count of adjacent digit<->letter boundaries ("x7q2" → 3). Random or
    machine-generated names alternate far more than human-chosen ones."""
    count = 0
    for a, b in zip(s, s[1:]):
        if (a.isdigit() and b.isalpha()) or (a.isalpha() and b.isdigit()):
            count += 1
    return count


def build_transformer_side_features(domain: str) -> dict:
    """Compute the 9 pattern-statistic side features for the char-transformer.

    Keys match ml.feature_contract.TRANSFORMER_SIDE_FEATURES. Pure function of
    the domain string; used by the transformer dataset and by build_features
    so the on-disk vector and the model input can never drift.
    """
    clean = str(domain).lower().strip()
    labels = clean.split(".")
    # max_consonant_run targets the name the registrant CHOSE (DGA tell), so it
    # must read the SLD. labels[0] was the leftmost label, which made the same
    # registrable score differently depending on its subdomain ("www" -> run 3).
    core = labels[-2] if len(labels) >= 2 else labels[0]

    return {
        "entropy": _shannon_entropy(clean.replace(".", "")),
        "digit_ratio": sum(c.isdigit() for c in clean) / max(len(clean), 1),
        "domain_length": len(clean),
        "hyphen_count": clean.count("-"),
        "vowel_ratio": _vowel_ratio(clean),
        "subdomain_depth": max(0, len(labels) - 2),
        "digit_letter_transitions": _digit_letter_transitions(clean),
        "max_consonant_run": _max_consonant_run(core),
        "subdomain_entropy": _subdomain_entropy(labels),
    }


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_features(
    domain: str,
    parsed_cert=None,          # ParsedCert from x509_parser (optional)
    enrichment: dict = None,   # output from enrichment modules (optional)
    graph_features: dict = None,  # output from graph layer (optional)
    tracker=None,              # RuntimeTracker for live collection (optional)
) -> FeatureVector:
    """
    Build a FeatureVector from a domain string + optional enrichment.

    Works in three modes:
      1. domain only         → lexical features only (21/38)
      2. domain + parsed_cert → lexical + cert features (28/38)
      3. all inputs          → full 38 features

    Args:
        domain: Domain to extract features from
        parsed_cert: Certificate object with cert metadata
        enrichment: Enrichment data (WHOIS, DNS, ASN)
        graph_features: Pre-computed graph features (offline mode)
        tracker: RuntimeTracker instance (live collection mode)
    """

    enrichment = enrichment or {}
    graph_features = graph_features or {}

    fv = FeatureVector()

    # ------------------------------------------------------------------ #
    # Lexical features — routed through the two shared builders so the
    # on-disk vector always equals what the models actually consume.
    # ------------------------------------------------------------------ #

    clean = domain.lower().strip()

    # Model A threat-intel features (10) — same function used at training
    # and inference time. NOTE: char_substitution_count is leet-only here;
    # multigraph shape confusables live in homograph_confusable_count.
    ti = build_model_a_features(clean)
    fv.tld_risk_score = ti["tld_risk_score"]
    fv.tld_category = ti["tld_category"]
    fv.brand_keyword_present = bool(ti["brand_keyword_present"])
    fv.brand_in_subdomain = bool(ti["brand_in_subdomain"])
    fv.edit_distance = ti["edit_distance"]
    fv.brand_edit_min_normalized = ti["brand_edit_min_normalized"]
    fv.char_substitution_count = ti["char_substitution_count"]
    fv.homograph_confusable_count = ti["homograph_confusable_count"]
    fv.suspicious_keyword_count = ti["suspicious_keyword_count"]
    fv.registrable_domain_in_wordlist = bool(ti["registrable_domain_in_wordlist"])

    # Char-transformer side features (9) — pattern statistics.
    side = build_transformer_side_features(clean)
    fv.entropy = side["entropy"]
    fv.digit_ratio = side["digit_ratio"]
    fv.domain_length = side["domain_length"]
    fv.hyphen_count = side["hyphen_count"]
    fv.vowel_ratio = side["vowel_ratio"]
    fv.subdomain_depth = side["subdomain_depth"]
    fv.digit_letter_transitions = side["digit_letter_transitions"]
    fv.max_consonant_run = side["max_consonant_run"]
    fv.subdomain_entropy = side["subdomain_entropy"]

    # Unrouted lexical extras (on-disk / analyst only)
    fv.repetition_score = _repetition_score(clean)
    fv.brand_edit_combo = _brand_edit_combo(fv.edit_distance, fv.tld_risk_score)

    # ------------------------------------------------------------------ #
    # Certificate metadata features
    # ------------------------------------------------------------------ #

    cert_serial = None
    if parsed_cert is not None:
        issuer_cn = (parsed_cert.issuer_cn or "").strip().lower()
        # issuer_org may be present-but-None (ParsedCertificate with no O
        # attribute) — getattr's default only covers a MISSING attribute, so
        # coalesce explicitly. Legacy ParsedCert names the field issuer_o.
        issuer_org = (
            getattr(parsed_cert, "issuer_org", None)
            or getattr(parsed_cert, "issuer_o", None)
            or ""
        ).strip().lower()
        
        # Robust LE detection matching LETSENCRYPT_ISSUER_CNS logic
        fv.issuer_is_letsencrypt = (
            "let's encrypt" in issuer_org or 
            "letsencrypt" in issuer_org or
            issuer_cn in {"r3", "r10", "r11", "r12", "r13", "r14", "e1", "e5", "e6", "e7", "e8", "e9"} or
            ("let's encrypt" in issuer_cn or "letsencrypt" in issuer_cn)
        )
        fv.validity_days = parsed_cert.validity_days or 0
        fv.san_count = int(getattr(parsed_cert, "san_count", 0) or 0)
        fv.wildcard_present = getattr(parsed_cert, "wildcard", getattr(parsed_cert, "wildcard_present", False))
        cert_serial = getattr(parsed_cert, "cert_serial", None)

        if parsed_cert.not_before:
            from datetime import datetime, timezone
            now = datetime.now(tz=timezone.utc)
            delta = now - parsed_cert.not_before
            fv.hours_since_issuance = delta.total_seconds() / 3600

        # New cert-metadata feature (32-feature schema)
        fv.free_cert_risk_combo = _free_cert_risk_combo(
            fv.issuer_is_letsencrypt, fv.wildcard_present, fv.tld_risk_score
        )

    # Graph-derived cert features (use tracker if available for live collection)
    if tracker and cert_serial:
        fv.cert_reuse_partner_count = tracker.get_cert_reuse_partners(domain, cert_serial)
        fv.issuer_diversity_score = tracker.get_issuer_diversity_score()
    else:
        fv.issuer_diversity_score = float(graph_features.get("issuer_diversity_score", 0.0))
        fv.cert_reuse_partner_count = int(graph_features.get("cert_reuse_partner_count", 0))



    # ------------------------------------------------------------------ #
    # Infrastructure / enrichment features
    # ------------------------------------------------------------------ #

    fv.domain_age_hours = float(
        enrichment.get("domain_age_hours", -1.0)
    )
    fv.asn = enrichment.get("asn")  # Expose ASN without reputation fabrication
    fv.current_ip_count = int(
        enrichment.get("current_ip_count", 0)








    )

    country = enrichment.get("registrant_country") or ""
    fv.registrant_country_risk = COUNTRY_RISK.get(
        str(country).upper(), 0.3
    )

    registrar = (enrichment.get("registrar") or "").lower()
    fv.registrar_risk_score = 0.3  # default unknown
    for reg_key, risk in REGISTRAR_RISK.items():
        if reg_key in registrar:
            fv.registrar_risk_score = risk
            break

    # ------------------------------------------------------------------ #
    # Graph-derived features
    # ------------------------------------------------------------------ #

    # Use tracker for live collection, otherwise use precomputed graph_features
    if tracker:
        fv.shared_ip_count = tracker.get_shared_ip_count(domain)
        fv.asn_domain_count = tracker.get_asn_domain_count(enrichment.get("asn"))
        fv.ns_degree = tracker.get_ns_degree(domain, enrichment.get("nameservers", []))
        fv.graph_component_size = tracker.get_graph_component_size(domain)
    else:
        fv.ns_degree = int(graph_features.get("ns_degree", 0))
        fv.shared_ip_count = int(graph_features.get("shared_ip_count", 0))
        fv.graph_component_size = int(graph_features.get("graph_component_size", 1))
        fv.asn_domain_count = int(graph_features.get("asn_domain_count", 0))

    return fv


# ---------------------------------------------------------------------------
# Batch builder — operates on domains_balanced.csv
# ---------------------------------------------------------------------------

def build_feature_matrix(csv_path: str) -> tuple:
    """
    Read domains_balanced.csv → build feature matrix X + label vector y.
    Returns (X: list[dict], y: list[int], domains: list[str])
    """
    import pandas as pd
    from parsing.x509_parser import parse_csv_row

    df = pd.read_csv(csv_path)
    X, y, domains = [], [], []

    for _, row in df.iterrows():
        domain = str(row["domain"])
        label = int(row["label"])

        parsed = parse_csv_row(dict(row))
        if parsed is None:
            continue

        fv = build_features(domain=domain, parsed_cert=parsed)
        X.append(fv.to_dict())
        y.append(label)
        domains.append(domain)

    return X, y, domains


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from parsing.x509_parser import parse_domain_string

    test_cases = [
        ("paypa1-secure-login.xyz",   1),
        ("login.microsoftonline.com", 0),
        ("amazon-verify-account.tk",  1),
        ("google.com",                0),
        ("secure-appleid.apple.com.verify-login.ru", 1),
    ]

    print(f"{'Domain':<45} {'Label':>5}  {'entropy':>7}  {'edit_dist':>9}  "
          f"{'tld_risk':>8}  {'brand':>5}  {'depth':>5}  {'subst':>5}")
    print("-" * 105)

    for domain, label in test_cases:
        parsed = parse_domain_string(domain)
        fv = build_features(domain=domain, parsed_cert=parsed)
        print(
            f"{domain:<45} {label:>5}  "
            f"{fv.entropy:>7.3f}  "
            f"{fv.edit_distance:>9.0f}  "
            f"{fv.tld_risk_score:>8.2f}  "
            f"{int(fv.brand_keyword_present):>5}  "
            f"{fv.subdomain_depth:>5}  "
            f"{fv.char_substitution_count:>5}"
        )

    print(f"\nTotal features: {len(FeatureVector.feature_names())}")
    print(f"Feature names: {FeatureVector.feature_names()}")