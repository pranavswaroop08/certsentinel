"""
collect_ct_live.py  —  RAW CT log collector for CertSentinel
Streams Google + Cloudflare CT logs and writes raw cert + domain data to CSV.
No scoring, no ML predictions — pure data collection only.

Fields written (per domain per cert):
  timestamp, domain, ct_log, cert_issuer, cert_serial,
  not_before, not_after, validity_days, san_count,
  wildcard_present, is_letsencrypt

Install: pip install requests certifi cryptography
Run:     python collect_ct_live.py
"""

import base64
import csv
import json
import os
import re
import signal
import struct
import sys
import threading
import time
from datetime import datetime, timezone

import certifi
import requests
from cryptography import x509
from cryptography.hazmat.backends import default_backend
from cryptography.x509.oid import NameOID

LETSENCRYPT_ISSUER_CNS = {"r3", "r10", "r11", "r12", "r13", "r14", "e1", "e5", "e6", "e7", "e8", "e9"}

def is_letsencrypt_issuer(issuer_cn: str, issuer_org: str = "") -> bool:
    cn = (issuer_cn or "").strip().lower()
    org = (issuer_org or "").strip().lower()
    if "let's encrypt" in org or "letsencrypt" in org:
        return True
    return cn in LETSENCRYPT_ISSUER_CNS


# ── PATHS ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "raw", "ct_live_domains.csv")
OUTPUT_FEATURES_CSV = os.path.join(BASE_DIR, "data", "raw", "ct_live_features.csv")

sys.path.insert(0, BASE_DIR)
from features.feature_builder import build_features, FeatureVector
from features.runtime_tracker import get_tracker
from features.enrichment import get_enrichment_provider

# ── CT LOGS ───────────────────────────────────────────────────────────────
CT_LOGS = [
    {"name": "Google",     "log": "argon2026h1",  "url": "https://ct.googleapis.com/logs/us1/argon2026h1/"},
    {"name": "Google",     "log": "xenon2026h1",  "url": "https://ct.googleapis.com/logs/eu1/xenon2026h1/"},
    {"name": "Google",     "log": "argon2025h2",  "url": "https://ct.googleapis.com/logs/us1/argon2025h2/"},
    {"name": "Google",     "log": "xenon2025h2",  "url": "https://ct.googleapis.com/logs/eu1/xenon2025h2/"},
    {"name": "Cloudflare", "log": "nimbus2026",   "url": "https://ct.cloudflare.com/logs/nimbus2026/"},
    {"name": "Cloudflare", "log": "nimbus2025",   "url": "https://ct.cloudflare.com/logs/nimbus2025/"},
]

# ── INFRA SKIP ────────────────────────────────────────────────────────────
# Internal / CDN / cloud infrastructure — not relevant for phishing research.
# These are suffix-matched against the full domain.
SKIP_SUFFIXES = (
    # AWS / cloud
    ".amazonaws.com",
    ".cloudfront.net",
    ".awsglobalaccelerator.com",
    ".elb.amazonaws.com",
    ".amplifyapp.com",
    ".aws.dev",
    ".sadbirds.aws",
    ".amdv.dynu.net",
    # Salesforce
    ".sfdc.net",
    ".salesforce.com",
    ".crm.dev",
    ".force.com",
    # Azure
    ".azure.com",
    ".azurewebsites.net",
    ".trafficmanager.net",
    ".cloudapp.net",
    # CDN
    ".akadns.net",
    ".akamai.net",
    ".akamaiedge.net",
    ".fastly.net",
    ".cloudflare.com",
    ".cloudflaressl.com",
    # Google
    ".googleusercontent.com",
    ".appspot.com",
    # CT infra
    ".certsbridge.com",
    ".symauth.net",
    ".quickbeam.ac",
    ".quickbeam.com",
    ".sfdcfd.cn",
    ".salesforce-ccaas.com",
    ".radiantlock.org",
    ".workdaysuvcareers.com",
    ".tab-shanghai-dev.com",
    # Internal
    ".internal",
    ".local",
    ".corp",
    ".lan",
)

SKIP_KEYWORDS = (
    "canary",
    "urawatchdog",
    "globaltest",
    "prod.canaries",
    "dns-fw",
    "cname.canary",
    "http-01",
    "dns-01",
    "tls-alpn-01",
    "acme",
    "ssl-ca-test",
)

# ── CSV SCHEMA ────────────────────────────────────────────────────────────
CSV_FIELDS = [
    "timestamp",        # UTC time this entry was processed
    "domain",           # individual domain from SAN (one row per domain)
    "ct_log",           # log name, e.g. "argon2026h1"
    "ct_source",        # operator, e.g. "Google" / "Cloudflare"
    "cert_issuer",      # CN of issuing CA
    "cert_serial",      # certificate serial number
    "not_before",       # cert validity start (UTC)
    "not_after",        # cert validity end   (UTC)
    "validity_days",    # not_after - not_before in days
    "san_count",        # total SAN entries in the certificate
    "wildcard_present", # True if any SAN is a wildcard (*.example.com)
    "is_letsencrypt",   # True if issuer is Let's Encrypt
]

# ── SCHEMA VALIDATION ────────────────────────────────────────────────────

def _read_header(path: str) -> list | None:
    """Read just the first row of an existing CSV. Returns None if the file
    doesn't exist or is empty."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
        return header
    except Exception:
        return None


def open_csv_with_schema_guard(path: str, fieldnames: list, label: str):
    """
    Open `path` for appending, but only if its existing header matches
    `fieldnames` exactly. If the file doesn't exist, create it fresh with
    the current header. If it exists with a *different* header (e.g. left
    over from an older version of the collector), never append to it —
    that silently corrupts the dataset with mixed schemas. Instead, route
    output to a new, timestamped file so old and new data stay separate
    and every file on disk has exactly one unambiguous schema.

    Returns (file_handle, csv.DictWriter, path_actually_used, is_new_file).
    """
    existing_header = _read_header(path)

    if existing_header is None:
        # No file yet (or empty file) — create normally.
        target = path
        is_new_file = True
    elif existing_header == fieldnames:
        # Schema matches — safe to keep appending.
        target = path
        is_new_file = False
    else:
        # Schema mismatch — do NOT append. Route to a new timestamped file.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base, ext = os.path.splitext(path)
        target = f"{base}.{stamp}{ext}"
        is_new_file = True
        with print_lock:
            print(f"{RED}[SCHEMA]{RST} {label} header mismatch detected for:")
            print(f"           {path}")
            print(f"           Existing header has {len(existing_header)} columns; "
                  f"current schema has {len(fieldnames)} columns.")
            print(f"           Refusing to append (would corrupt the dataset).")
            print(f"           Writing this run's {label} output to a new file instead:")
            print(f"           {target}")

    fh = open(target, "a", newline="", encoding="utf-8")
    writer_obj = csv.DictWriter(fh, fieldnames=fieldnames)
    if is_new_file:
        writer_obj.writeheader()
    return fh, writer_obj, target, is_new_file


# ── SHARED STATE ──────────────────────────────────────────────────────────
total            = 0
running          = True
start_time       = time.time()
csv_lock         = threading.Lock()
print_lock       = threading.Lock()
stats_lock       = threading.Lock()
fout             = None
writer           = None
fout_features    = None
writer_features  = None
OUTPUT_CSV_PATH          = None  # actual path written to this run (may differ from OUTPUT_CSV)
OUTPUT_FEATURES_CSV_PATH = None

# ── COUNTERS ──────────────────────────────────────────────────────────────
# NOTE on semantics: total_seen / filtered_suffix / filtered_keyword /
# filtered_san / passed_filters are all incremented inside parse_cert(),
# i.e. PER LOG ENTRY, before domain-level dedup runs. A domain that is
# reissued or cross-logged multiple times will pass the lexical filters
# (and increment passed_filters) every time it's seen, even though it may
# only ever be *written* once per 24h. skipped_dedup and total (the
# "Unique domains written" count) are the only two counters that reflect
# post-dedup, actually-emitted state.
total_seen       = 0   # SAN names seen across all entries (pre-filter)
filtered_suffix  = 0   # dropped by SKIP_SUFFIXES
filtered_keyword = 0   # dropped by SKIP_KEYWORDS
filtered_san     = 0   # dropped because cert had >=50 SANs
passed_filters   = 0   # survived lexical filters (pre-dedup, may double-count reissues)
skipped_dedup    = 0   # suppressed by the 24h domain dedup window (post-filter)

# ── DEDUPLICATION ─────────────────────────────────────────────────────────
_seen_domains       = {}  # domain -> last_seen_timestamp
_seen_lock          = threading.Lock()
DEDUP_WINDOW_SECONDS = 86400
# How often (in seconds) to sweep _seen_domains for stale entries so the
# dict doesn't grow unboundedly on a long-running process. This does not
# change dedup semantics — an entry is only ever evicted once it is older
# than the dedup window, at which point it would no longer have blocked a
# re-emission anyway.
DEDUP_CLEANUP_INTERVAL_SECONDS = 1800  # 30 minutes
_last_dedup_cleanup = time.time()

# ── PER-LOG COVERAGE TRACKING ────────────────────────────────────────────
# Diagnostic only — does not affect filtering, dedup, or emission. Tracks
# how many entries each individual CT log actually contributed this run,
# so a log going quiet/unreachable/rate-limited shows up explicitly in the
# shutdown report instead of only showing up as a lower aggregate total.
_log_entries_seen = {f"{l['name']}/{l['log']}": 0 for l in CT_LOGS}
_log_stats_lock   = threading.Lock()

# ── SQS INTEGRATION ────────────────────────────────────────────────────────
ENABLE_SQS = os.environ.get("ENABLE_SQS", "false").lower() == "true"

_sqs = None
_sqs_buf: list = []
_sqs_buf_lock = threading.Lock()
SQS_BATCH = 10

if ENABLE_SQS:
    sys.path.insert(0, BASE_DIR)
    from ingestion.sqs_producer import SQSProducer
    _sqs = SQSProducer()


SESSION = requests.Session()
SESSION.verify = certifi.where()
SESSION.headers.update({"User-Agent": "CertSentinel/1.0"})

# ── ANSI COLOURS ──────────────────────────────────────────────────────────
GRN  = "\033[92m"
YEL  = "\033[93m"
CYN  = "\033[96m"
GREY = "\033[90m"
RED  = "\033[91m"
RST  = "\033[0m"
BOLD = "\033[1m"


# ── DOMAIN HELPERS ────────────────────────────────────────────────────────

VALID_DOMAIN_RE = re.compile(
    r'^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$'
)





def looks_valid(domain: str) -> bool:
    """Basic sanity check — must be a well-formed public domain."""
    d = domain.lower()
    if not VALID_DOMAIN_RE.match(d):
        return False
    parts = d.split(".")
    # Reject IDN/punycode — needs separate handling, store raw
    if any(p.startswith("xn--") for p in parts):
        return False
    # TLD must be 2-10 chars
    if not 2 <= len(parts[-1]) <= 10:
        return False
    return True


# ── CT LOG API ────────────────────────────────────────────────────────────

def get_tree_size(log_url: str) -> int | None:
    try:
        r = SESSION.get(f"{log_url}ct/v1/get-sth", timeout=10)
        r.raise_for_status()
        return r.json()["tree_size"]
    except Exception as e:
        with print_lock:
            print(f"\n{RED}[STH ERROR]{RST} {log_url}")
            print(f"  Type: {type(e).__name__}")
            print(f"  Detail: {repr(e)}")
        return None


def get_entries(log_url: str, start: int, end: int) -> list | None:
    try:
        r = SESSION.get(
            f"{log_url}ct/v1/get-entries",
            params={"start": start, "end": end},
            timeout=20,
        )
        r.raise_for_status()
        return r.json().get("entries", [])
    except Exception as e:
        with print_lock:
            print(f"\n{RED}[GET_ENTRIES ERROR]{RST} {log_url} [{start}-{end}]")
            print(f"  Type: {type(e).__name__}")
            print(f"  Detail: {repr(e)}")
        return None


# ── CERT EXTRACTION ───────────────────────────────────────────────────────

def cert_der_from_entry(entry: dict) -> bytes | None:
    """
    Extract the leaf certificate DER bytes from a CT log entry.

    MerkleTreeLeaf layout (RFC 6962 §3.4):
      [0]      version        (1 byte,  must be 0)
      [1]      leaf_type      (1 byte,  must be 0 = timestamped_entry)
      [2:10]   timestamp      (8 bytes, milliseconds since epoch)
      [10:12]  entry_type     (2 bytes, 0=x509_entry  1=precert_entry)

      entry_type == 0  (x509_entry):
        [12:15]          cert_len   (3-byte big-endian uint24)
        [15:15+cert_len] cert DER   ← parse this

      entry_type == 1  (precert_entry):
        [12:44]  issuer_key_hash (32 bytes)
        [44:47]  tbs_len
        [47:…]   TBSCertificate  ← NOT a full cert, can't parse directly

    For precerts, extra_data holds the PrecertChainEntry (RFC 6962 §3.2):
      [0:3]          pre_cert_len   (uint24)
      [3:3+cert_len] pre_certificate DER  ← parse this (it's a valid X.509 cert
                                              with a poison extension)
    """
    try:
        leaf = base64.b64decode(entry.get("leaf_input", ""))
    except Exception:
        return None

    if len(leaf) < 12:
        return None

    entry_type = struct.unpack(">H", leaf[10:12])[0]

    # ── x509_entry: cert is inside leaf_input ────────────────────────────
    if entry_type == 0:
        if len(leaf) < 15:
            return None
        cert_len = struct.unpack(">I", b"\x00" + leaf[12:15])[0]
        end = 15 + cert_len
        if end > len(leaf) or cert_len == 0:
            return None
        return leaf[15:end]

    # ── precert_entry: cert is first entry in extra_data ─────────────────
    elif entry_type == 1:
        try:
            extra = base64.b64decode(entry.get("extra_data", ""))
        except Exception:
            return None
        if len(extra) < 6:
            return None
        cert_len = struct.unpack(">I", b"\x00" + extra[0:3])[0]
        end = 3 + cert_len
        if end > len(extra) or cert_len == 0:
            return None
        return extra[3:end]

    return None


def parse_cert(entry: dict) -> dict | None:
    """
    Parse one CT log entry.
    Returns a dict with cert metadata + cleaned list of domains,
    or None if the entry should be skipped.
    """
    global total_seen, filtered_san, filtered_suffix, filtered_keyword, passed_filters

    der = cert_der_from_entry(entry)
    if not der:
        return None

    try:
        cert = x509.load_der_x509_certificate(der, default_backend())
    except Exception:
        return None

    # ── Issuer CN and Org ──────────────────────────────────────────────────
    try:
        issuer_cn = cert.issuer.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
    except Exception:
        issuer_cn = "Unknown"
    
    try:
        issuer_org = cert.issuer.get_attributes_for_oid(NameOID.ORGANIZATION_NAME)[0].value
    except Exception:
        issuer_org = ""


    # ── Validity dates (handle both tz-aware and tz-naive cryptography versions) ──
    try:
        not_before = cert.not_valid_before_utc
        not_after  = cert.not_valid_after_utc
    except AttributeError:
        nb = cert.not_valid_before
        na = cert.not_valid_after
        not_before = nb if nb.tzinfo else nb.replace(tzinfo=timezone.utc)
        not_after  = na if na.tzinfo else na.replace(tzinfo=timezone.utc)

    validity_days = (not_after - not_before).days
    cert_serial   = str(cert.serial_number)

    # ── SANs ──────────────────────────────────────────────────────────────
    try:
        san_ext    = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        raw_names  = [n.value for n in san_ext.value if isinstance(n, x509.DNSName)]
        san_count  = len(raw_names)
    except x509.ExtensionNotFound:
        # Fall back to CN
        raw_names = [a.value for a in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
        san_count = len(raw_names)

    if san_count >= 50:
        with stats_lock:
            for raw in raw_names:
                if isinstance(raw, str):
                    cleaned = raw.lower().lstrip("*.").strip()
                    if cleaned and looks_valid(cleaned):
                        total_seen += 1
                        filtered_san += 1
        return None

    wildcard_present = any(str(n).startswith("*") for n in raw_names)
    is_letsencrypt = is_letsencrypt_issuer(issuer_cn, issuer_org)

    # ── Clean domains ─────────────────────────────────────────────────────
    clean_domains = []
    temp_seen = 0
    temp_suffix = 0
    temp_keyword = 0
    temp_passed = 0

    for raw in raw_names:
        if not isinstance(raw, str):
            continue
        cleaned = raw.lower().lstrip("*.").strip()
        if cleaned and looks_valid(cleaned):
            temp_seen += 1
            if any(cleaned.endswith(s) for s in SKIP_SUFFIXES):
                temp_suffix += 1
                continue
            if any(k in cleaned for k in SKIP_KEYWORDS):
                temp_keyword += 1
                continue
            temp_passed += 1
            clean_domains.append(cleaned)

    with stats_lock:
        total_seen += temp_seen
        filtered_suffix += temp_suffix
        filtered_keyword += temp_keyword
        passed_filters += temp_passed

    if not clean_domains:
        return None

    return {
        "domains":          clean_domains,
        "cert_issuer":      issuer_cn,
        "cert_serial":      cert_serial,
        "not_before":       not_before.strftime("%Y-%m-%d %H:%M:%S"),
        "not_after":        not_after.strftime("%Y-%m-%d %H:%M:%S"),
        "validity_days":    validity_days,
        "san_count":        san_count,
        "wildcard_present": wildcard_present,
        "is_letsencrypt":   is_letsencrypt,
    }


# ── EMIT ──────────────────────────────────────────────────────────────────

def truncate(s: str, n: int = 55) -> str:
    return s[:n - 3] + "..." if len(s) > n else s


def _flush_sqs():
    global _sqs_buf
    if not _sqs_buf or not _sqs:
        return
    batch = _sqs_buf[:]
    _sqs_buf = []
    _sqs.put_batch(batch)


class LiveCert:
    def __init__(self, meta: dict):
        self.issuer_cn = meta.get("cert_issuer", "Unknown")
        self.validity_days = int(meta.get("validity_days", 0))
        self.san_count = int(meta.get("san_count", 0))
        self.wildcard_present = meta.get("wildcard_present", False)
        self.wildcard = self.wildcard_present
        self.not_before = None
        self.not_after = None
        
        nb_str = meta.get("not_before")
        if nb_str:
            try:
                self.not_before = datetime.strptime(nb_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except Exception:
                pass
                
        na_str = meta.get("not_after")
        if na_str:
            try:
                self.not_after = datetime.strptime(na_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except Exception:
                pass


def emit(domain: str, log_name: str, log_source: str, ts: str, meta: dict):
    global total
    total += 1

    row = {
        "timestamp":        ts,
        "domain":           domain,
        "ct_log":           log_name,
        "ct_source":        log_source,
        "cert_issuer":      meta["cert_issuer"],
        "cert_serial":      meta["cert_serial"],
        "not_before":       meta["not_before"],
        "not_after":        meta["not_after"],
        "validity_days":    meta["validity_days"],
        "san_count":        meta["san_count"],
        "wildcard_present": meta["wildcard_present"],
        "is_letsencrypt":   meta["is_letsencrypt"],
    }

    # Get tracker and enrichment provider
    tracker = get_tracker()
    enrichment_provider = get_enrichment_provider()

    # NOTE: record_first_seen(domain) is deliberately deferred until AFTER
    # build_features() below. Recording it here would make
    # first_seen_days_ago read back its own just-written timestamp
    # (now - now ≈ 0) for every row. By reading first and recording after,
    # a domain first observed in a previous run reports a real age (loaded
    # from the persistent store) while a brand-new domain honestly reports
    # -1 (unknown).

    # Build features in real-time with enrichment and tracking
    try:
        cert_obj = LiveCert(meta)
        cert_obj.cert_serial = meta["cert_serial"]

        # Perform enrichment (lightweight, cached)
        enrichment_data = {}
        try:
            enrich = enrichment_provider.enrich_domain(domain)

            # Record IPs, nameservers, ASN in tracker
            for ip in enrich.get("ips", []):
                tracker.record_ip(domain, ip)

            for ns in enrich.get("nameservers", []):
                tracker.record_ns(domain, ns)

            if enrich.get("asn"):
                tracker.record_asn(domain, enrich["asn"])

            # Compute enrichment features
            creation_date = enrich.get("creation_date")
            if creation_date:
                age_delta = datetime.now(timezone.utc) - creation_date
                enrichment_data["domain_age_hours"] = age_delta.total_seconds() / 3600.0
            else:
                enrichment_data["domain_age_hours"] = -1.0

            enrichment_data["asn"] = enrich.get("asn")
            enrichment_data["registrar"] = enrich.get("registrar") or ""
            enrichment_data["registrant_country"] = enrich.get("country") or ""
            enrichment_data["nameservers"] = enrich.get("nameservers") or []
            enrichment_data["current_ip_count"] = len(enrich.get("ips") or [])

        except Exception as e:
            # Enrichment failed, use defaults
            pass

        fv = build_features(
            domain=domain,
            parsed_cert=cert_obj,
            enrichment=enrichment_data,
            graph_features={},
            tracker=tracker
        )
        feat_dict = fv.to_dict()
        feat_dict["domain"] = domain
    except Exception as exc:
        with print_lock:
            print(f"{RED}[FEAT_ERR]{RST} Failed to extract features for {domain}: {exc}")
        feat_dict = None

    # Persist first_seen AFTER reading it above, so the next run can compute a
    # real first_seen_days_ago for this domain (see note before build_features).
    tracker.record_first_seen(domain)

    with csv_lock:
        if not running:
            return
        writer.writerow(row)
        fout.flush()
        if feat_dict and writer_features:
            writer_features.writerow(feat_dict)
            fout_features.flush()

    if ENABLE_SQS:
        with _sqs_buf_lock:
            _sqs_buf.append(row)
            if len(_sqs_buf) >= SQS_BATCH:
                _flush_sqs()

    # ── Console display ───────────────────────────────────────────────────
    tags = []
    if meta["is_letsencrypt"]:
        tags.append(f"{CYN}LE{RST}")
    if meta["wildcard_present"]:
        tags.append(f"{YEL}wildcard{RST}")
    if meta["san_count"] > 10:
        tags.append(f"{GREY}{meta['san_count']} SANs{RST}")

    tag_str      = "  " + " ".join(tags) if tags else ""
    issuer_short = truncate(meta["cert_issuer"], 35)
    d_display    = truncate(domain, 55)

    with print_lock:
        print(
            f"  {d_display:<57}"
            f"  {GREY}{issuer_short:<37} {meta['validity_days']:>4}d{RST}"
            f"{tag_str}"
        )

    if total % 200 == 0:
        elapsed = max(time.time() - start_time, 1)
        with print_lock:
            print(f"  {GREY}── {total:,} collected | {total / elapsed:.0f}/sec ──{RST}")


def _maybe_cleanup_seen_domains(now_ts: float):
    """
    Periodically evict entries from _seen_domains that have already aged
    out of the dedup window. This does NOT change dedup semantics: an
    entry past the window no longer blocks anything anyway, so removing
    it is purely a memory-bound housekeeping step. Runs at most once per
    DEDUP_CLEANUP_INTERVAL_SECONDS and is cheap relative to that interval,
    so it has no measurable effect on per-certificate throughput.
    """
    global _last_dedup_cleanup
    if now_ts - _last_dedup_cleanup < DEDUP_CLEANUP_INTERVAL_SECONDS:
        return
    with _seen_lock:
        # Re-check inside the lock in case another thread just cleaned up.
        if now_ts - _last_dedup_cleanup < DEDUP_CLEANUP_INTERVAL_SECONDS:
            return
        stale = [d for d, last_seen in _seen_domains.items()
                 if now_ts - last_seen >= DEDUP_WINDOW_SECONDS]
        for d in stale:
            del _seen_domains[d]
        _last_dedup_cleanup = now_ts
        if stale:
            with print_lock:
                print(f"  {GREY}[cleanup] evicted {len(stale):,} stale dedup entries "
                      f"({len(_seen_domains):,} remaining){RST}")


def process_entries(entries: list, log_name: str, log_source: str):
    global skipped_dedup

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    tracker = get_tracker()
    now_ts = time.time()

    key = f"{log_source}/{log_name}"
    with _log_stats_lock:
        _log_entries_seen[key] = _log_entries_seen.get(key, 0) + len(entries)

    _maybe_cleanup_seen_domains(now_ts)

    for entry in entries:
        result = parse_cert(entry)
        if not result:
            continue

        cert_serial = result.get("cert_serial", "")
        issuer_cn = result.get("cert_issuer", "")

        # Record CT log for this cert (even if we've seen it before)
        for domain in result["domains"]:
            tracker.record_cert(domain, cert_serial, issuer_cn, log_name)

        # Now emit features for each domain (if not seen in the last 24 hours)
        for domain in result["domains"]:
            with _seen_lock:
                last_seen = _seen_domains.get(domain, 0.0)
                if now_ts - last_seen < DEDUP_WINDOW_SECONDS:
                    with stats_lock:
                        skipped_dedup += 1
                    print(f"SKIP: {domain}")
                    continue
                print(f"NEW : {domain}")
                _seen_domains[domain] = now_ts

            emit(domain, log_name, log_source, ts, result)


# ── POLL THREAD ───────────────────────────────────────────────────────────

def poll_log(log: dict):
    log_url    = log["url"]
    log_name   = log["log"]
    log_source = log["name"]
    key        = f"{log_source}/{log_name}"

    tree_size = get_tree_size(log_url)
    if tree_size is None or tree_size == 0:
        with print_lock:
            print(f"  {RED}[SKIP]{RST} {log_source} / {log_name} — unreachable or failed to get STH")
        with _log_stats_lock:
            _log_entries_seen[key] = -1  # sentinel: never came up at all
        return

    with print_lock:
        print(f"  {GRN}[LIVE]{RST} {log_source:<12} {log_name:<20} tip={tree_size:,}")

    BACKLOG = 256
    current = max(0, tree_size - BACKLOG)
    BATCH   = 256
    POLL    = 3          # seconds between tree-size checks
    empty_fetch_streak = 0

    while running:
        try:
            new_size = get_tree_size(log_url)
            if new_size is None:
                raise Exception("Failed to retrieve Signed Tree Head (STH)")
            if new_size <= current:
                time.sleep(POLL)
                continue

            new_count = new_size - current
            with print_lock:
                print(f"\n  {YEL}[+]{RST} {log_source}/{log_name}: {new_count:,} new certs\n")

            while current < new_size and running:
                end     = min(current + BATCH - 1, new_size - 1)
                entries = get_entries(log_url, current, end)
                if entries is None:
                    raise Exception("Failed to retrieve log entries")
                
                if entries:
                    empty_fetch_streak = 0
                    process_entries(entries, log_name, log_source)
                    current = end + 1
                else:
                    empty_fetch_streak += 1
                    if empty_fetch_streak == 5:
                        with print_lock:
                            print(f"  {RED}[WARN]{RST} {log_source}/{log_name}: "
                                  f"get-entries returning empty repeatedly despite "
                                  f"{new_size - current:,} unread entries — "
                                  f"check network/rate-limit on this log")
                    time.sleep(1)
                    break

        except Exception as exc:
            with print_lock:
                print(f"  {RED}[ERR]{RST} {log_source}/{log_name}: {exc}")
            time.sleep(15)


# ── MAIN ──────────────────────────────────────────────────────────────────

def stop_handler(sig, frame):
    global running, total_seen, filtered_suffix, filtered_keyword, filtered_san, passed_filters, skipped_dedup
    running = False
    elapsed = max(time.time() - start_time, 1)

    print(f"\n\n{BOLD}{'='*55}{RST}")
    print(f"{BOLD}  STOPPED{RST}")
    print(f"{'='*55}")
    print(f"  Runtime   : {elapsed:.0f}s")
    print(f"  Collected : {total:,} domains")
    print(f"  Rate      : {total / elapsed:.1f} domains/sec")
    print(f"  CSV       : {OUTPUT_CSV_PATH if OUTPUT_CSV_PATH else OUTPUT_CSV}")
    print(f"\n{BOLD}  Pipeline Stats (pre-dedup counts can include repeat sightings){RST}")
    print(f"    Total SAN Names Seen      : {total_seen:,}")
    print(f"    Filtered by Suffix        : {filtered_suffix:,}")
    print(f"    Filtered by Keyword       : {filtered_keyword:,}")
    print(f"    Filtered by SAN Count     : {filtered_san:,}")
    print(f"    Passed Lexical Filters    : {passed_filters:,}   {GREY}(pre-dedup; may count the same domain more than once){RST}")
    print(f"    Skipped (24h Dedup)       : {skipped_dedup:,}   {GREY}(already emitted within the last 24h){RST}")
    print(f"    Unique Domains Written    : {total:,}   {GREY}(actual rows added to CSV this run){RST}")
    print(f"\n{BOLD}  Per-Log Entry Coverage:{RST}")
    with _log_stats_lock:
        for key, count in _log_entries_seen.items():
            if count == -1:
                print(f"    {key:<26} {RED}UNREACHABLE — never came up{RST}")
            else:
                print(f"    {key:<26} {count:,} entries")
    print(f"{'='*55}")

    if ENABLE_SQS:
        with _sqs_buf_lock:
            _flush_sqs()

    if fout:
        fout.close()
    if fout_features:
        fout_features.close()
    sys.exit(0)


def run():
    global writer, fout, writer_features, fout_features, OUTPUT_CSV_PATH, OUTPUT_FEATURES_CSV_PATH

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    fout, writer, OUTPUT_CSV_PATH, _ = open_csv_with_schema_guard(
        OUTPUT_CSV, CSV_FIELDS, "domains CSV"
    )

    feature_fields = ["domain"] + FeatureVector.feature_names()
    fout_features, writer_features, OUTPUT_FEATURES_CSV_PATH, _ = open_csv_with_schema_guard(
        OUTPUT_FEATURES_CSV, feature_fields, "features CSV"
    )

    signal.signal(signal.SIGINT, stop_handler)

    print(f"\n{BOLD}{'='*55}{RST}")
    print(f"{BOLD}  CertSentinel — CT Log Raw Collector{RST}")
    print(f"{'='*55}")
    print(f"  Sources : Google · Cloudflare (4 + 2 logs)")
    print(f"  Output  : {OUTPUT_CSV_PATH}")
    print(f"  Columns : {', '.join(CSV_FIELDS)}")
    print(f"  {CYN}LE{RST} = Let's Encrypt   {YEL}wildcard{RST} = wildcard cert")
    print(f"{BOLD}{'-'*55}{RST}\n")

    for log in CT_LOGS:
        t = threading.Thread(target=poll_log, args=(log,), daemon=True)
        t.start()
        time.sleep(0.15)

    print(f"\n  {GREY}Streaming live. CT logs update every ~15-60s.{RST}")
    print(f"  {GREY}{'domain':<57}  {'issuer':<37} {'days'}{RST}\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_handler(None, None)


if __name__ == "__main__":
    run()