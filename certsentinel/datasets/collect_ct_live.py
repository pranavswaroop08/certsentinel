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
import urllib3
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
# CT logs are SHARDED BY CERTIFICATE EXPIRY date. A cert issued today with
# ~90-day validity expires ~3 months out, so it lands in the shard covering
# that future window -- shards for past windows go quiet and never grow again.
# Keep this list on the shards covering [today + typical validity]:
#   ~90-day certs (Let's Encrypt et al.) -> current half-year + next
#   ~1-year certs                        -> next year's shards
# Measured 2026-07-14: the 2025h2/2026h1 shards' STHs were 40-52 min stale and
# near-frozen, while the shards below publish a new STH every ~1 min.
CT_LOGS = [
    {"name": "Google",     "log": "argon2026h2",  "url": "https://ct.googleapis.com/logs/us1/argon2026h2/"},
    {"name": "Google",     "log": "xenon2026h2",  "url": "https://ct.googleapis.com/logs/eu1/xenon2026h2/"},
    {"name": "Google",     "log": "argon2027h1",  "url": "https://ct.googleapis.com/logs/us1/argon2027h1/"},
    {"name": "Google",     "log": "xenon2027h1",  "url": "https://ct.googleapis.com/logs/eu1/xenon2027h1/"},
    {"name": "Cloudflare", "log": "nimbus2026",   "url": "https://ct.cloudflare.com/logs/nimbus2026/"},
    {"name": "Cloudflare", "log": "nimbus2027",   "url": "https://ct.cloudflare.com/logs/nimbus2027/"},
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

# ── COUNTERS ──────────────────────────────────────────────────────────────
total_seen       = 0
filtered_suffix  = 0
filtered_keyword = 0
filtered_san     = 0
kept             = 0

# ── DEDUPLICATION ─────────────────────────────────────────────────────────
_seen_domains    = {}  # domain -> last_seen_timestamp
_seen_lock       = threading.Lock()

SEEN_TTL         = 86400.0    # re-emit a domain if unseen for this long
_SEEN_PRUNE_EVERY = 3600.0    # sweep expired dedup entries at most hourly
_last_seen_prune = 0.0


def _prune_seen(now_ts: float) -> int:
    """Drop dedup entries older than SEEN_TTL. Caller must hold _seen_lock.

    Behavior-preserving: an entry past the TTL can never suppress an emit (the
    `now - last_seen < SEEN_TTL` test already lets it through and overwrites
    it), so removing it changes nothing except memory. Without this the dict
    grew one entry per unique domain forever — at ~37 domains/sec a multi-day
    accumulation reaches millions of entries.

    NOTE: the RuntimeTracker maps (cert/ip/ns/asn -> domains, union-find) are
    deliberately NOT pruned here. They are cumulative-within-run BY DESIGN —
    that population-scale property is exactly what the graph features encode
    (and why those features are excluded from the shipped stack; see
    ml/measure_deployment_stack.py). Evicting from them would silently change
    Model B's inputs mid-run. For very long collections, restart the collector
    to reset the graph context rather than expiring it underneath the model.
    """
    global _last_seen_prune
    if now_ts - _last_seen_prune < _SEEN_PRUNE_EVERY:
        return 0
    _last_seen_prune = now_ts
    stale = [d for d, t in _seen_domains.items() if now_ts - t >= SEEN_TTL]
    for d in stale:
        del _seen_domains[d]
    return len(stale)

# ── SUBSCRIBERS ───────────────────────────────────────────────────────────
# In-process consumers of live feature rows (e.g. ml/score_live_stream.py):
# each callable receives the feat_dict right after it is written to CSV.
# Exceptions are swallowed so a consumer bug can never kill collection.
SUBSCRIBERS: list = []

# Suppress the per-domain console feed (a scoring consumer usually owns the
# console instead).
QUIET = False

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


# One Session per poll thread: requests.Session is NOT thread-safe, and the six
# log threads sharing one session corrupted pooled connections (RemoteDisconnected
# bursts). Each session retries transient failures (connection drops, DNS blips,
# 429/5xx) with backoff instead of surfacing them to the poll loop.
_thread_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.verify = certifi.where()
        s.headers.update({"User-Agent": "CertSentinel/1.0"})
        retry = urllib3.util.Retry(
            total=4, connect=4, read=2,
            backoff_factor=1.5,                      # 0s, 1.5s, 3s, 6s
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = requests.adapters.HTTPAdapter(max_retries=retry)
        s.mount("https://", adapter)
        _thread_local.session = s
    return s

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

_last_tree_size_error: dict[str, float] = {}   # log_url -> last time we printed its error


def get_tree_size(log_url: str, log_label: str | None = None) -> int:
    try:
        r = _session().get(f"{log_url}ct/v1/get-sth", timeout=10)
        r.raise_for_status()
        return r.json()["tree_size"]
    except Exception as exc:
        # Silent 0-returns used to make stalls undiagnosable (looked identical to
        # "no new certs"). Surface the real cause, rate-limited to once/30s/log so
        # a sustained outage doesn't spam the console.
        now = time.time()
        if log_label and now - _last_tree_size_error.get(log_url, 0) > 30:
            _last_tree_size_error[log_url] = now
            with print_lock:
                print(f"  {RED}[GET-STH FAIL]{RST} {log_label}: {exc}")
        return 0


_last_get_entries_error: dict[str, float] = {}


def get_entries(log_url: str, start: int, end: int, log_label: str | None = None) -> list:
    try:
        r = _session().get(
            f"{log_url}ct/v1/get-entries",
            params={"start": start, "end": end},
            timeout=20,
        )
        r.raise_for_status()
        return r.json().get("entries", [])
    except Exception as exc:
        now = time.time()
        if log_label and now - _last_get_entries_error.get(log_url, 0) > 30:
            _last_get_entries_error[log_url] = now
            with print_lock:
                print(f"  {RED}[GET-ENTRIES FAIL]{RST} {log_label}: {exc}")
        return []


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
    global total_seen, filtered_san, filtered_suffix, filtered_keyword, kept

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
    temp_kept = 0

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
            temp_kept += 1
            clean_domains.append(cleaned)

    with stats_lock:
        total_seen += temp_seen
        filtered_suffix += temp_suffix
        filtered_keyword += temp_keyword
        kept += temp_kept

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
    # `total += 1` is a read-modify-write; six poll threads racing on it lose
    # updates, so the final "Collected: N" summary under-reported. The other
    # counters already use stats_lock — use it here too.
    with stats_lock:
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

    # Record first seen in tracker (cert already recorded in process_entries)
    tracker.record_first_seen(domain)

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

    with csv_lock:
        if not running:
            return
        writer.writerow(row)
        fout.flush()
        if feat_dict and writer_features:
            writer_features.writerow(feat_dict)
            fout_features.flush()

    if feat_dict:
        for fn in SUBSCRIBERS:
            try:
                fn(feat_dict)
            except Exception:
                pass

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

    if QUIET:
        return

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


def process_entries(entries: list, log_name: str, log_source: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    tracker = get_tracker()
    now_ts = time.time()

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
                _prune_seen(now_ts)          # hourly sweep; no-op in between
                last_seen = _seen_domains.get(domain, 0.0)
                if now_ts - last_seen < SEEN_TTL:
                    continue
                _seen_domains[domain] = now_ts

            emit(domain, log_name, log_source, ts, result)


# ── POLL THREAD ───────────────────────────────────────────────────────────

def poll_log(log: dict):
    log_url    = log["url"]
    log_name   = log["log"]
    log_source = log["name"]

    label = f"{log_source}/{log_name}"
    tree_size = get_tree_size(log_url, label)
    while tree_size == 0 and running:
        # Don't kill the thread on a startup blip -- keep retrying so a
        # transient DNS/connection failure can't silently disable a log
        # for the whole run.
        with print_lock:
            print(f"  {RED}[RETRY]{RST} {label} — unreachable, retrying in 30s")
        time.sleep(30)
        tree_size = get_tree_size(log_url, label)
    if not running:
        return

    with print_lock:
        print(f"  {GRN}[LIVE]{RST} {log_source:<12} {log_name:<20} tip={tree_size:,}")

    current = tree_size  # start from the current tip; collect new entries only
    BATCH   = 256
    POLL    = 20         # seconds between tree-size checks (STHs publish every
                         # ~15-60 min; 3s polling just hammered the endpoints)
    HEARTBEAT = 120      # seconds between "still waiting" pings when nothing moves
    last_heartbeat = time.time()

    while running:
        try:
            new_size = get_tree_size(log_url, label)
            if new_size <= current:
                now = time.time()
                if now - last_heartbeat > HEARTBEAT:
                    last_heartbeat = now
                    with print_lock:
                        print(f"  {GREY}[..]{RST} {label}: still at tip={current:,}, "
                              f"no new signed tree head yet{RST}")
                time.sleep(POLL)
                continue

            new_count = new_size - current
            with print_lock:
                print(f"\n  {YEL}[+]{RST} {log_source}/{log_name}: {new_count:,} new certs\n")

            while current < new_size and running:
                end     = min(current + BATCH - 1, new_size - 1)
                entries = get_entries(log_url, current, end, label)
                if entries:
                    process_entries(entries, log_name, log_source)
                    # Logs may return fewer entries than requested (RFC 6962
                    # allows capping; Google caps well below 256). Advance by
                    # what actually arrived or every unreturned cert is skipped.
                    current += len(entries)
                else:
                    time.sleep(1)
                    break

        except Exception as exc:
            with print_lock:
                print(f"  {RED}[ERR]{RST} {log_source}/{log_name}: {exc}")
            time.sleep(15)


# ── MAIN ──────────────────────────────────────────────────────────────────

def stop_handler(sig, frame):
    global running, total_seen, filtered_suffix, filtered_keyword, filtered_san, kept
    running = False
    elapsed = max(time.time() - start_time, 1)

    print(f"\n\n{BOLD}{'='*55}{RST}")
    print(f"{BOLD}  STOPPED{RST}")
    print(f"{'='*55}")
    print(f"  Runtime   : {elapsed:.0f}s")
    print(f"  Collected : {total:,} domains")
    print(f"  Rate      : {total / elapsed:.1f} domains/sec")
    print(f"  CSV       : {OUTPUT_CSV}")
    print(f"\n{BOLD}  Filtering Stats:{RST}")
    print(f"    Total Seen       : {total_seen:,}")
    print(f"    Filtered Suffix  : {filtered_suffix:,}")
    print(f"    Filtered Keyword : {filtered_keyword:,}")
    print(f"    Filtered SAN     : {filtered_san:,}")
    print(f"    Kept / Written   : {kept:,}")
    print(f"{'='*55}")

    if ENABLE_SQS:
        with _sqs_buf_lock:
            _flush_sqs()

    if fout:
        fout.close()
    if fout_features:
        fout_features.close()
    sys.exit(0)


def _open_append_csv(path: str, fieldnames: list):
    """Open `path` for append with a DictWriter over `fieldnames`, reconciling
    the on-disk header against the current schema first.

      * new / empty file            -> write the header.
      * existing header == schema    -> append, no header rewrite.
      * existing header != schema    -> the file predates a schema change
        (e.g. FeatureVector grew from 32 to 38 fields). Appending current-width
        rows under the old header produces mixed-width rows that corrupt the
        CSV and break pandas.read_csv downstream (the 2026-07 ct_live_features
        drift). Rotate the stale file aside and start a fresh one with the
        correct header instead of silently drifting.

    Returns (file_handle, DictWriter).
    """
    existing_header = None
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", newline="", encoding="utf-8") as fh:
            first_line = fh.readline()
        if first_line:
            existing_header = next(csv.reader([first_line]), None)

    if existing_header is not None and existing_header != fieldnames:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = f"{path}.{stamp}.schema-mismatch.bak"
        os.replace(path, backup)
        with print_lock:
            print(f"  {YEL}[SCHEMA]{RST} {os.path.basename(path)}: on-disk header "
                  f"({len(existing_header)} cols) != current schema "
                  f"({len(fieldnames)} cols). Rotated to "
                  f"{os.path.basename(backup)}; starting a fresh file.")
        existing_header = None  # path no longer exists -> fresh file below

    fout = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    if existing_header is None:
        writer.writeheader()
    return fout, writer


def init_outputs():
    """Open the append-mode CSV logs. Callable by external drivers
    (ml/score_live_stream.py) that don't want run()'s console/signal setup —
    the raw CSVs keep accumulating either way (they feed the Model B baseline
    refits and the multi-day pool)."""
    global writer, fout, writer_features, fout_features

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fout, writer = _open_append_csv(OUTPUT_CSV, CSV_FIELDS)
    feature_fields = ["domain"] + FeatureVector.feature_names()
    fout_features, writer_features = _open_append_csv(OUTPUT_FEATURES_CSV, feature_fields)


def start_polling():
    """Start one daemon poll thread per CT log."""
    for log in CT_LOGS:
        t = threading.Thread(target=poll_log, args=(log,), daemon=True)
        t.start()
        time.sleep(0.15)


def run():
    init_outputs()
    signal.signal(signal.SIGINT, stop_handler)

    print(f"\n{BOLD}{'='*55}{RST}")
    print(f"{BOLD}  CertSentinel — CT Log Raw Collector{RST}")
    print(f"{'='*55}")
    print(f"  Sources : Google · Cloudflare (4 + 2 logs)")
    print(f"  Output  : {OUTPUT_CSV}")
    print(f"  Columns : {', '.join(CSV_FIELDS)}")
    print(f"  {CYN}LE{RST} = Let's Encrypt   {YEL}wildcard{RST} = wildcard cert")
    print(f"{BOLD}{'-'*55}{RST}\n")

    start_polling()

    print(f"\n  {GREY}Streaming live. Log operators publish a new signed tree head on their own")
    print(f"  schedule (often 15-60 min, not seconds) -- expect quiet gaps between bursts.{RST}")
    print(f"  {GREY}{'domain':<57}  {'issuer':<37} {'days'}{RST}\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_handler(None, None)


if __name__ == "__main__":
    run()