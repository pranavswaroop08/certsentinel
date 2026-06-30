"""
enrichment.py — Platform-independent enrichment for domain metadata via DNS and RDAP APIs.
Provides domain_age, registrar, country, ASN lookups with fallback handling.
No reliance on external CLI tools (whois, dig, nslookup).
"""

import socket
import requests
from typing import Optional, Dict, Any
from datetime import datetime, timezone
import re
import dns.resolver


class EnrichmentProvider:
    """Lightweight enrichment provider with caching and fallback."""

    def __init__(self):
        self.cache = {}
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
        Lookup ASN for an IP address using Cymru DNS service (platform-independent).
        Returns ASN number or None if lookup fails.
        Note: ASN reputation scoring requires external threat-intelligence source.
        """
        try:
            # Use Team Cymru DNS-based ASN lookup
            # Reverse IP and query origin.asn.cymru.com
            parts = ip.split('.')
            if len(parts) != 4:
                return None
            reversed_ip = '.'.join(reversed(parts))
            query = f"{reversed_ip}.origin.asn.cymru.com"

            resolver = dns.resolver.Resolver()
            resolver.timeout = 2
            resolver.lifetime = 2
            answers = resolver.resolve(query, 'TXT')

            for rdata in answers:
                txt = str(rdata).strip('"')
                # Format: "ASN | IP | BGP Prefix | CC | Registry | Allocated"
                # Example: "15169 | 8.8.8.8/24 | US | arin | 1992-12-01"
                parts = txt.split('|')
                if parts:
                    asn_str = parts[0].strip()
                    return int(asn_str)
        except Exception:
            pass
        return None

    def get_whois_info(self, domain: str) -> Dict[str, Any]:
        """
        Get WHOIS info for domain age, registrar, country via RDAP API.
        Platform-independent alternative to CLI whois.
        """
        result = {
            "creation_date": None,
            "registrar": None,
            "country": None,
        }

        try:
            # Use RDAP (Registration Data Access Protocol) via HTTP
            # Bootstrap service from IANA
            tld = domain.split('.')[-1]
            rdap_url = self._get_rdap_url(tld, domain)

            if not rdap_url:
                return result

            response = requests.get(rdap_url, timeout=5)
            if response.status_code != 200:
                return result

            data = response.json()

            # Extract creation date
            events = data.get('events', [])
            for event in events:
                if event.get('eventAction') == 'registration':
                    date_str = event.get('eventDate', '')
                    if date_str:
                        try:
                            result["creation_date"] = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
                        except Exception:
                            pass
                        break

            # Extract registrar
            entities = data.get('entities', [])
            for entity in entities:
                roles = entity.get('roles', [])
                if 'registrar' in roles:
                    vcard = entity.get('vcardArray', [[], []])
                    if len(vcard) > 1:
                        for entry in vcard[1]:
                            if isinstance(entry, list) and len(entry) > 3 and entry[0] == 'fn':
                                result["registrar"] = entry[3]
                                break
                    break

            # Extract country
            for entity in entities:
                roles = entity.get('roles', [])
                if 'registrant' in roles:
                    vcard = entity.get('vcardArray', [[],[]])
                    if len(vcard) > 1:
                        for entry in vcard[1]:
                            if isinstance(entry, list) and len(entry) > 1 and entry[0] == 'adr':
                                # Address format: ['adr', {}, 'text', [pobox, extended, street, city, region, postal, country]]
                                if len(entry) > 3 and isinstance(entry[3], list) and len(entry[3]) > 6:
                                    result["country"] = entry[3][6]
                                    break
                    break

        except Exception:
            pass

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

        # ASN lookup from first IP
        if enrichment["ips"]:
            enrichment["asn"] = self.get_asn(enrichment["ips"][0])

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
