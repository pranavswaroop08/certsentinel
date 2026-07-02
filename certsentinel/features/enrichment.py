"""
enrichment.py — Platform-independent enrichment for domain metadata via DNS and RDAP APIs.
Provides domain_age, registrar, country, ASN lookups with fallback handling.
No reliance on external CLI tools (whois, dig, nslookup).
"""

import socket
import time
import requests
from typing import Optional, Dict, Any
from datetime import datetime, timezone
import re
import dns.resolver


# Minimal country-name → ISO-3166-alpha-2 map for the cases RDAP servers
# spell out in full instead of using the vCard `cc` parameter. Only common
# names are included; anything else falls through as the raw value (which is
# usually already a 2-letter code) and is normalised in build_features.
_COUNTRY_NAME_TO_ISO: Dict[str, str] = {
    "UNITED STATES": "US", "UNITED STATES OF AMERICA": "US", "USA": "US",
    "UNITED KINGDOM": "GB", "GREAT BRITAIN": "GB",
    "RUSSIA": "RU", "RUSSIAN FEDERATION": "RU",
    "CHINA": "CN", "PEOPLE'S REPUBLIC OF CHINA": "CN",
    "GERMANY": "DE", "FRANCE": "FR", "AUSTRALIA": "AU",
    "INDIA": "IN", "BRAZIL": "BR", "UKRAINE": "UA", "NIGERIA": "NG",
    "CANADA": "CA", "NETHERLANDS": "NL", "JAPAN": "JP",
}


def _normalize_country(value: Optional[str]) -> Optional[str]:
    """Normalise an RDAP country value to an ISO-3166 alpha-2 code."""
    if not value:
        return None
    v = str(value).strip()
    if len(v) == 2 and v.isalpha():
        return v.upper()
    return _COUNTRY_NAME_TO_ISO.get(v.upper(), v.upper())


class EnrichmentProvider:
    """Lightweight enrichment provider with caching and fallback."""

    def __init__(self):
        self.cache = {}          # domain → DNS info
        self.whois_cache = {}    # domain → WHOIS/RDAP info
        self.asn_cache = {}      # ip → ASN (avoids repeat Cymru lookups)
        self._rdap_bootstrap = None

    def get_dns_info(self, domain: str) -> Dict[str, Any]:
        """Resolve domain to IPs and extract nameservers (platform-independent)."""
        if domain in self.cache:
            return self.cache[domain]

        result = {
            "ips": [],
            "nameservers": [],
            "asn": None,
        }

        try:
            # Resolve A records
            ips = socket.getaddrinfo(domain, None, socket.AF_INET)
            result["ips"] = list(set(ip[4][0] for ip in ips))
        except Exception:
            pass

        try:
            # Get nameservers via dnspython
            resolver = dns.resolver.Resolver()
            answers = resolver.resolve(domain, 'NS')
            result["nameservers"] = [str(rdata.target).rstrip('.') for rdata in answers]
        except Exception:
            pass

        self.cache[domain] = result
        return result

    def get_asn(self, ip: str) -> Optional[int]:
        """
        Lookup ASN for a single IPv4 address using the Team Cymru DNS service.
        Returns the ASN number, or None if the lookup genuinely fails.

        Robustness fixes:
          * Result is cached per-IP so repeated domains on the same host don't
            re-query Cymru.
          * The ASN field can carry MULTIPLE origin ASes for multi-homed
            prefixes, e.g. "3356 6461 | 4.0.0.0/9 | US | arin | ...". The old
            code did int("3356 6461") which raised and yielded None. We now
            take the first whitespace-separated token.
          * NXDOMAIN (no origin mapping) is treated as a definitive "no ASN",
            while transient timeouts get one retry before giving up.

        Note: ASN reputation scoring still requires an external
        threat-intelligence source — this only exposes the raw ASN.
        """
        if ip in self.asn_cache:
            return self.asn_cache[ip]

        parts = ip.split('.')
        if len(parts) != 4:
            # Cymru origin.asn lookup here is IPv4-only; skip IPv6/malformed.
            self.asn_cache[ip] = None
            return None

        reversed_ip = '.'.join(reversed(parts))
        query = f"{reversed_ip}.origin.asn.cymru.com"

        for attempt in range(2):
            try:
                resolver = dns.resolver.Resolver()
                resolver.timeout = 3
                resolver.lifetime = 3
                answers = resolver.resolve(query, 'TXT')

                for rdata in answers:
                    txt = str(rdata).strip('"')
                    # Format: "ASN | BGP Prefix | CC | Registry | Allocated"
                    # ASN may be multiple ASes: "3356 6461 | 4.0.0.0/9 | ..."
                    fields = txt.split('|')
                    if not fields:
                        continue
                    tokens = fields[0].split()
                    if tokens and tokens[0].isdigit():
                        asn = int(tokens[0])
                        self.asn_cache[ip] = asn
                        return asn
                # Answer with no parseable ASN → definitive miss.
                self.asn_cache[ip] = None
                return None
            except dns.resolver.NXDOMAIN:
                # No origin mapping for this IP — do not fabricate; cache miss.
                self.asn_cache[ip] = None
                return None
            except Exception:
                # Transient (timeout/servfail) — retry once, then give up.
                if attempt == 0:
                    continue
                return None
        return None

    def _rdap_get(self, url: str) -> Optional[dict]:
        """
        Fetch an RDAP document with retries, exponential backoff and explicit
        429 (rate-limit) handling. Returns the parsed JSON dict, or None if the
        resource is genuinely unavailable.

        This replaces the old single-shot `requests.get(..., timeout=5)` which
        silently returned nothing on the first timeout or 429 — the main reason
        domain_age_hours collapsed to -1 in practice.
        """
        delay = 1.0
        for attempt in range(3):
            try:
                resp = requests.get(
                    url,
                    timeout=8,
                    headers={"Accept": "application/rdap+json"},
                )
            except Exception:
                # Connection error / timeout — back off and retry.
                time.sleep(delay)
                delay *= 2
                continue

            if resp.status_code == 200:
                try:
                    return resp.json()
                except Exception:
                    return None

            if resp.status_code == 429:
                # Respect Retry-After when present, else exponential backoff.
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    time.sleep(min(float(retry_after), 10.0))
                else:
                    time.sleep(delay)
                delay *= 2
                continue

            if resp.status_code in (500, 502, 503, 504):
                # Transient server-side error — retry.
                time.sleep(delay)
                delay *= 2
                continue

            # 404 / 403 / etc. — definitive, no point retrying.
            return None

        return None

    @staticmethod
    def _parse_rdap_date(date_str: str) -> Optional[datetime]:
        """Parse an RDAP eventDate, tolerating trailing 'Z' and naive values."""
        if not date_str:
            return None
        try:
            dt = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            return None

    @staticmethod
    def _country_from_vcard(vcard_entries: list) -> Optional[str]:
        """
        Pull a country out of a jCard (vcardArray[1]). Country can live either
        in the `adr` value array (index 6) or in the entry's `cc` parameter —
        we check both. Returns a raw country token (normalised by the caller).
        """
        for entry in vcard_entries:
            if not (isinstance(entry, list) and len(entry) >= 4 and entry[0] == 'adr'):
                continue
            params = entry[1] if isinstance(entry[1], dict) else {}
            cc = params.get('cc') or params.get('CC')
            if cc:
                return cc
            val = entry[3]
            if isinstance(val, list) and len(val) > 6 and val[6]:
                return val[6]
            # Some servers pack the whole address into a label string.
            label = params.get('label')
            if isinstance(label, str) and label.strip():
                # Last non-empty line of a postal label is usually the country.
                lines = [ln.strip() for ln in re.split(r'[\n,]', label) if ln.strip()]
                if lines:
                    return lines[-1]
        return None

    def get_whois_info(self, domain: str) -> Dict[str, Any]:
        """
        Get WHOIS info for domain age, registrar, country via RDAP API.
        Platform-independent alternative to CLI whois. Results are cached per
        domain so re-observed domains don't re-hit RDAP.
        """
        if domain in self.whois_cache:
            return self.whois_cache[domain]

        result = {
            "creation_date": None,
            "registrar": None,
            "country": None,
        }

        try:
            tld = domain.split('.')[-1]
            rdap_url = self._get_rdap_url(tld, domain)
            if not rdap_url:
                self.whois_cache[domain] = result
                return result

            data = self._rdap_get(rdap_url)
            if not data:
                self.whois_cache[domain] = result
                return result

            # ── Creation date ────────────────────────────────────────────
            # Primary action is 'registration'; some registries only publish
            # 'last changed'/'last update', which we accept as a lower bound
            # for domain age rather than emitting -1.
            events = data.get('events', []) or []
            events_by_action = {}
            for event in events:
                action = (event.get('eventAction') or '').strip().lower()
                if action and action not in events_by_action:
                    events_by_action[action] = event.get('eventDate', '')

            for action in ('registration', 'registered', 'creation', 'last changed', 'last update'):
                dt = self._parse_rdap_date(events_by_action.get(action, ''))
                if dt:
                    result["creation_date"] = dt
                    break

            entities = data.get('entities', []) or []

            # ── Registrar ────────────────────────────────────────────────
            for entity in entities:
                if 'registrar' in (entity.get('roles', []) or []):
                    vcard = entity.get('vcardArray', [[], []])
                    if len(vcard) > 1:
                        for entry in vcard[1]:
                            if (isinstance(entry, list) and len(entry) > 3
                                    and entry[0] == 'fn'):
                                result["registrar"] = entry[3]
                                break
                    break

            # ── Registrant country ───────────────────────────────────────
            # GDPR frequently redacts the registrant, so fall back through
            # administrative/technical contacts before giving up. Only a
            # genuinely absent country stays None (→ 0.3 default downstream).
            country = None
            for wanted_role in ('registrant', 'administrative', 'technical'):
                for entity in entities:
                    if wanted_role in (entity.get('roles', []) or []):
                        vcard = entity.get('vcardArray', [[], []])
                        if len(vcard) > 1:
                            country = self._country_from_vcard(vcard[1])
                        # Some RDAP servers expose a top-level 'country' too.
                        if not country:
                            country = entity.get('country')
                        if country:
                            break
                if country:
                    break

            result["country"] = _normalize_country(country)

        except Exception:
            pass

        self.whois_cache[domain] = result
        return result

    def _load_rdap_bootstrap(self):
        if self._rdap_bootstrap is not None:
            return self._rdap_bootstrap
        try:
            r = requests.get("https://data.iana.org/rdap/dns.json", timeout=5)
            data = r.json()
            m = {}
            for entry in data.get("services", []):
                tlds, urls = entry[0], entry[1]
                for tld in tlds:
                    m[tld.lower()] = urls[0].rstrip("/")
            self._rdap_bootstrap = m
        except Exception:
            self._rdap_bootstrap = {}
        return self._rdap_bootstrap

    def _get_rdap_url(self, tld: str, domain: str) -> Optional[str]:
        """Get RDAP bootstrap URL for TLD."""
        base = self._load_rdap_bootstrap().get(tld.lower())
        return f"{base}/domain/{domain}" if base else None

    def enrich_domain(self, domain: str) -> Dict[str, Any]:
        """Comprehensive enrichment: DNS + WHOIS + ASN."""
        enrichment = {
            "ips": [],
            "nameservers": [],
            "asn": None,
            "creation_date": None,
            "registrar": None,
            "country": None,
        }

        # DNS lookup
        dns_info = self.get_dns_info(domain)
        enrichment["ips"] = dns_info.get("ips", [])
        enrichment["nameservers"] = dns_info.get("nameservers", [])

        # ASN lookup: try every resolved IP, not just the first. Fresh CT
        # domains often round-robin across hosts and the first A record may
        # have no Cymru origin mapping while a later one does.
        for ip in enrichment["ips"]:
            asn = self.get_asn(ip)
            if asn is not None:
                enrichment["asn"] = asn
                break

        # WHOIS lookup
        whois_info = self.get_whois_info(domain)
        enrichment["creation_date"] = whois_info.get("creation_date")
        enrichment["registrar"] = whois_info.get("registrar")
        enrichment["country"] = whois_info.get("country")

        return enrichment


# Global singleton
_provider = EnrichmentProvider()

def get_enrichment_provider() -> EnrichmentProvider:
    """Get the global enrichment provider instance."""
    return _provider
