"""
parsing/x509_parser.py
=======================

CertSentinel — Stage 1 (Parse + Filter Layer) X.509 certificate parser.

Single responsibility
----------------------
    Parse certificate -> return certificate metadata.

That is all this module does. It does not know about graph node IDs,
campaign infrastructure-node sets, feature-vector layouts, or legacy
output shapes — those are owned by graph_layer.py, campaign_module.py,
feature_builder.py, and pivot_engine.py respectively, all of which
consume the plain fields below directly. It also does not compute any
derived/semantic judgment about a certificate (e.g. "is this issuer
Let's Encrypt", "is this campaign-linked") — only raw facts read off the
certificate are exposed; derivations belong in feature_builder.py.

The field set is deliberately narrow: it covers exactly what current
CertSentinel feature engineering, certificate-reuse detection, and graph/
campaign relationship-building need now or in the near-term roadmap, not
every attribute X.509 makes available.

Public API
----------
External callers should depend on :func:`parse_certificate`, the
:class:`ParsedCertificate` it returns, the :class:`CertEncoding` enum
(needed to pass ``encoding=...`` explicitly), and the two exception
types. :class:`X509CertificateParser` is an implementation detail —
``parse_certificate`` is the supported entry point, so the class is
intentionally left out of ``__all__`` even though nothing prevents
importing it directly if a caller has a specific reason to.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Union

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import dsa, ec, ed448, ed25519, rsa
from cryptography.x509.oid import NameOID, SignatureAlgorithmOID

logger = logging.getLogger("certsentinel.parsing.x509_parser")

__all__ = [
    "CertEncoding",
    "X509ParserError",
    "CertificateDecodingError",
    "CertificateLoadError",
    "ParsedCertificate",
    "parse_certificate",
]


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------
# Only two failure modes are fatal (raised to the caller): bad input type/
# empty payload, and "the cryptography backend can't construct a Certificate
# object at all under either encoding." Everything else (a missing or
# malformed extension, an unreadable Name attribute) is caught locally,
# recorded in ParsedCertificate.parsing_warnings, and replaced with a safe
# default.
class X509ParserError(Exception):
    """Base class for all errors raised by :mod:`parsing.x509_parser`."""


class CertificateDecodingError(X509ParserError):
    """Raised when the raw input cannot even be treated as certificate bytes
    (wrong Python type, empty payload, ``None``)."""


class CertificateLoadError(X509ParserError):
    """Raised when the cryptography/OpenSSL backend cannot construct a
    :class:`cryptography.x509.Certificate` from the supplied bytes under
    either PEM or DER interpretation."""


class CertEncoding(str, Enum):
    """Supported input encodings. ``AUTO`` (default) sniffs the PEM
    ``-----BEGIN CERTIFICATE-----`` marker and falls back to the other
    encoding if the first guess fails to parse."""

    PEM = "PEM"
    DER = "DER"
    AUTO = "AUTO"


# Friendly signature-algorithm names for the OIDs that actually occur on
# CA/Browser-Forum-compliant TLS certificates. Built from the public
# `SignatureAlgorithmOID` constants, not a private API. Anything not in
# this table (e.g. GOST) falls back to its raw dotted OID string.
_SIGNATURE_ALGORITHM_LABELS: dict[str, str] = {
    SignatureAlgorithmOID.RSA_WITH_SHA1.dotted_string: "sha1WithRSAEncryption",
    SignatureAlgorithmOID.RSA_WITH_SHA224.dotted_string: "sha224WithRSAEncryption",
    SignatureAlgorithmOID.RSA_WITH_SHA256.dotted_string: "sha256WithRSAEncryption",
    SignatureAlgorithmOID.RSA_WITH_SHA384.dotted_string: "sha384WithRSAEncryption",
    SignatureAlgorithmOID.RSA_WITH_SHA512.dotted_string: "sha512WithRSAEncryption",
    SignatureAlgorithmOID.RSASSA_PSS.dotted_string: "RSASSA-PSS",
    SignatureAlgorithmOID.ECDSA_WITH_SHA1.dotted_string: "ecdsa-with-SHA1",
    SignatureAlgorithmOID.ECDSA_WITH_SHA224.dotted_string: "ecdsa-with-SHA224",
    SignatureAlgorithmOID.ECDSA_WITH_SHA256.dotted_string: "ecdsa-with-SHA256",
    SignatureAlgorithmOID.ECDSA_WITH_SHA384.dotted_string: "ecdsa-with-SHA384",
    SignatureAlgorithmOID.ECDSA_WITH_SHA512.dotted_string: "ecdsa-with-SHA512",
    SignatureAlgorithmOID.ED25519.dotted_string: "ed25519",
    SignatureAlgorithmOID.ED448.dotted_string: "ed448",
    SignatureAlgorithmOID.DSA_WITH_SHA1.dotted_string: "dsa-with-sha1",
    SignatureAlgorithmOID.DSA_WITH_SHA256.dotted_string: "dsa-with-sha256",
}


@dataclass(frozen=True)
class ParsedCertificate:
    """Flat result of parsing one X.509 certificate. Every field is a
    scalar or a plain ``list[str]`` — no nested sub-dataclasses.

    ``parsing_warnings`` is the one exception to "only certificate facts":
    it's not certificate metadata, it's the error-handling/observability
    record for this parse call (which fields fell back to a safe default
    and why), which is what makes the "safe extension extraction" and
    "malformed certificate handling" behavior actually inspectable.
    """

    fingerprint_sha256: str
    fingerprint_sha1: str
    serial_number: str
    version: int

    issuer_dn: Optional[str]
    issuer_cn: Optional[str]
    issuer_org: Optional[str]
    issuer_ou: Optional[str]
    issuer_country: Optional[str]
    issuer_state: Optional[str]
    issuer_locality: Optional[str]

    subject_dn: Optional[str]
    subject_cn: Optional[str]
    subject_org: Optional[str]
    subject_ou: Optional[str]
    subject_country: Optional[str]
    subject_state: Optional[str]
    subject_locality: Optional[str]

    not_before: Optional[datetime]
    not_after: Optional[datetime]

    validity_days: Optional[int]
    hours_since_issuance: Optional[float]

    san_domains: list[str]
    san_count: int
    wildcard_present: bool

    public_key_algorithm: str
    public_key_type: str
    public_key_size: Optional[int]
    public_key_curve: Optional[str]

    signature_algorithm: Optional[str]
    signature_hash_algorithm: Optional[str]

    is_ca: bool
    path_length: Optional[int]

    subject_key_identifier: Optional[str]
    authority_key_identifier: Optional[str]

    parsing_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable view: identical fields, with datetimes
        rendered as ISO-8601 strings. No consumer-specific shaping."""
        d = asdict(self)
        d["not_before"] = self.not_before.isoformat() if self.not_before else None
        d["not_after"] = self.not_after.isoformat() if self.not_after else None
        return d


class X509CertificateParser:
    """Stateless, reusable parser for X.509 certificates from CT log
    workflows.

    Usage::

        parser = X509CertificateParser()
        parsed = parser.parse(pem_or_der_bytes)
        record = parsed.to_dict()
    """

    def parse(
        self,
        cert_data: Union[bytes, str],
        encoding: CertEncoding = CertEncoding.AUTO,
        *,
        now: Optional[datetime] = None,
    ) -> ParsedCertificate:
        """Parse a single X.509 certificate.

        :param cert_data: PEM text/bytes or raw DER bytes.
        :param encoding: ``CertEncoding.AUTO`` (default), ``PEM``, or ``DER``.
        :param now: Reference timestamp used to compute
            ``hours_since_issuance``. Defaults to the current wall-clock
            time (``datetime.now(timezone.utc)``) when omitted, which is
            what production callers should rely on. Tests that assert on
            ``hours_since_issuance`` should pass a fixed ``now`` so the
            assertion doesn't depend on how long the test took to run.
        :raises CertificateDecodingError: input is not bytes/str, or empty.
        :raises CertificateLoadError: the cryptography backend could not
            construct a certificate object under any attempted encoding.
        :returns: A :class:`ParsedCertificate`. Non-fatal extraction issues
            are reported via ``parsing_warnings`` rather than raised.
        """
        raw_bytes = self._normalize_input(cert_data)
        reference_time = now if now is not None else datetime.now(timezone.utc)

        if encoding == CertEncoding.AUTO:
            cert, _ = self._resolve_and_load(raw_bytes)
        else:
            cert = self._load_certificate(raw_bytes, encoding)

        warnings: list[str] = []

        version = self._extract_version(cert, warnings)
        serial = self._extract_serial(cert, warnings)
        (
            issuer_dn,
            issuer_cn,
            issuer_org,
            issuer_ou,
            issuer_country,
            issuer_state,
            issuer_locality,
        ) = self._extract_name_fields(cert.issuer, warnings, "issuer")
        (
            subject_dn,
            subject_cn,
            subject_org,
            subject_ou,
            subject_country,
            subject_state,
            subject_locality,
        ) = self._extract_name_fields(cert.subject, warnings, "subject")
        signature_algorithm, signature_hash_algorithm = self._extract_signature_algorithm(cert, warnings)
        pub_type, pub_size, pub_curve = self._extract_public_key(cert, warnings)
        not_before, not_after, validity_days, hours_since_issuance = self._extract_validity(
            cert, warnings, reference_time
        )
        san_domains, san_count, wildcard_present = self._extract_san(cert, warnings)
        is_ca, path_length = self._extract_basic_constraints(cert, warnings)
        ski, aki = self._extract_key_identifiers(cert, warnings)
        fingerprint_sha256 = self._extract_fingerprint(cert, hashes.SHA256(), "fingerprint_sha256", warnings)
        fingerprint_sha1 = self._extract_fingerprint(cert, hashes.SHA1(), "fingerprint_sha1", warnings)

        if not san_domains and not subject_cn:
            warnings.append(
                "no SAN dNSName entries and no subject CN; certificate carries no "
                "extractable hostname (possible CA certificate or malformed entry)"
            )

        return ParsedCertificate(
            fingerprint_sha256=fingerprint_sha256,
            fingerprint_sha1=fingerprint_sha1,
            serial_number=serial,
            version=version,
            issuer_dn=issuer_dn,
            issuer_cn=issuer_cn,
            issuer_org=issuer_org,
            issuer_ou=issuer_ou,
            issuer_country=issuer_country,
            issuer_state=issuer_state,
            issuer_locality=issuer_locality,
            subject_dn=subject_dn,
            subject_cn=subject_cn,
            subject_org=subject_org,
            subject_ou=subject_ou,
            subject_country=subject_country,
            subject_state=subject_state,
            subject_locality=subject_locality,
            not_before=not_before,
            not_after=not_after,
            validity_days=validity_days,
            hours_since_issuance=hours_since_issuance,
            san_domains=san_domains,
            san_count=san_count,
            wildcard_present=wildcard_present,
            public_key_algorithm=pub_type,
            public_key_type=pub_type,
            public_key_size=pub_size,
            public_key_curve=pub_curve,
            signature_algorithm=signature_algorithm,
            signature_hash_algorithm=signature_hash_algorithm,
            is_ca=is_ca,
            path_length=path_length,
            subject_key_identifier=ski,
            authority_key_identifier=aki,
            parsing_warnings=warnings,
        )

    # -- input normalization / loading -----------------------------------------
    @staticmethod
    def _normalize_input(cert_data: Union[bytes, str]) -> bytes:
        if isinstance(cert_data, bytes):
            payload = cert_data
        elif isinstance(cert_data, str):
            payload = cert_data.encode("utf-8")
        else:
            raise CertificateDecodingError(
                f"cert_data must be bytes or str, got {type(cert_data).__name__}"
            )
        if not payload or not payload.strip():
            raise CertificateDecodingError("Received an empty certificate payload.")
        return payload

    @staticmethod
    def _looks_like_pem(payload: bytes) -> bool:
        return b"-----BEGIN CERTIFICATE-----" in payload

    def _load_certificate(self, raw_bytes: bytes, encoding: CertEncoding) -> x509.Certificate:
        try:
            if encoding == CertEncoding.PEM:
                return x509.load_pem_x509_certificate(raw_bytes)
            return x509.load_der_x509_certificate(raw_bytes)
        except ValueError as exc:
            raise CertificateLoadError(
                f"Failed to load certificate as {encoding.value}: {exc}"
            ) from exc
        except Exception as exc:  # defensive: unexpected OpenSSL/backend error
            raise CertificateLoadError(
                f"Unexpected error loading certificate as {encoding.value}: {exc}"
            ) from exc

    def _resolve_and_load(self, raw_bytes: bytes) -> tuple[x509.Certificate, str]:
        primary, secondary = (
            (CertEncoding.PEM, CertEncoding.DER)
            if self._looks_like_pem(raw_bytes)
            else (CertEncoding.DER, CertEncoding.PEM)
        )
        try:
            cert = self._load_certificate(raw_bytes, primary)
            return cert, primary.value
        except CertificateLoadError as primary_error:
            try:
                cert = self._load_certificate(raw_bytes, secondary)
                return cert, secondary.value
            except CertificateLoadError:
                raise primary_error

    # -- field extractors --------------------------------------------------------
    @staticmethod
    def _extract_version(cert: x509.Certificate, warnings: list[str]) -> int:
        try:
            return cert.version.value + 1
        except Exception as exc:
            warnings.append(f"version: {exc}")
            return 0

    @staticmethod
    def _extract_serial(cert: x509.Certificate, warnings: list[str]) -> str:
        try:
            return str(cert.serial_number)
        except Exception as exc:
            warnings.append(f"serial_number: {exc}")
            return "0"

    @staticmethod
    def _extract_name_fields(
        name: x509.Name, warnings: list[str], role: str
    ) -> tuple[
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[str],
    ]:
        try:
            def _first(oid: x509.ObjectIdentifier) -> Optional[str]:
                values = name.get_attributes_for_oid(oid)
                if not values:
                    return None
                v = values[0].value
                return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)

            return (
                name.rfc4514_string() or None,
                _first(NameOID.COMMON_NAME),
                _first(NameOID.ORGANIZATION_NAME),
                _first(NameOID.ORGANIZATIONAL_UNIT_NAME),
                _first(NameOID.COUNTRY_NAME),
                _first(NameOID.STATE_OR_PROVINCE_NAME),
                _first(NameOID.LOCALITY_NAME),
            )
        except Exception as exc:
            warnings.append(f"{role}_name: {exc}")
            return None, None, None, None, None, None, None

    @staticmethod
    def _extract_signature_algorithm(
        cert: x509.Certificate, warnings: list[str]
    ) -> tuple[Optional[str], Optional[str]]:
        signature_algorithm: Optional[str] = None
        signature_hash_algorithm: Optional[str] = None
        try:
            oid = cert.signature_algorithm_oid.dotted_string
            signature_algorithm = _SIGNATURE_ALGORITHM_LABELS.get(oid, oid)
        except Exception as exc:
            warnings.append(f"signature_algorithm: {exc}")
        try:
            hash_algorithm = cert.signature_hash_algorithm
            signature_hash_algorithm = hash_algorithm.name.upper() if hash_algorithm else None
        except Exception as exc:
            warnings.append(f"signature_hash_algorithm: {exc}")
        return signature_algorithm, signature_hash_algorithm

    @staticmethod
    def _extract_public_key(
        cert: x509.Certificate, warnings: list[str]
    ) -> tuple[str, Optional[int], Optional[str]]:
        try:
            pub = cert.public_key()
            if isinstance(pub, rsa.RSAPublicKey):
                return "RSA", pub.key_size, None
            if isinstance(pub, ec.EllipticCurvePublicKey):
                curve = getattr(pub.curve, "name", None)
                return "EC", pub.key_size, curve
            if isinstance(pub, dsa.DSAPublicKey):
                return "DSA", pub.key_size, None
            if isinstance(pub, ed25519.Ed25519PublicKey):
                return "Ed25519", 256, None
            if isinstance(pub, ed448.Ed448PublicKey):
                return "Ed448", 448, None
            return type(pub).__name__, None, None
        except Exception as exc:
            warnings.append(f"public_key: {exc}")
            return "UNKNOWN", None, None

    @staticmethod
    def _get_utc_datetime(cert: x509.Certificate, attr_prefix: str) -> datetime:
        """Use the timezone-aware accessor (``not_valid_before_utc`` /
        ``not_valid_after_utc``) when available, falling back to the legacy
        naive accessor on older ``cryptography`` releases."""
        utc_attr = f"{attr_prefix}_utc"
        if hasattr(cert, utc_attr):
            dt = getattr(cert, utc_attr)
        else:  # pragma: no cover - only on very old cryptography versions
            dt = getattr(cert, attr_prefix)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _extract_validity(
        self, cert: x509.Certificate, warnings: list[str], reference_time: datetime
    ) -> tuple[Optional[datetime], Optional[datetime], Optional[int], Optional[float]]:
        try:
            not_before = self._get_utc_datetime(cert, "not_valid_before")
            not_after = self._get_utc_datetime(cert, "not_valid_after")
            return (
                not_before,
                not_after,
                (not_after - not_before).days,
                (reference_time - not_before).total_seconds() / 3600.0,
            )
        except Exception as exc:
            warnings.append(f"validity: {exc}")
            return None, None, None, None

    @staticmethod
    def _extract_san(cert: x509.Certificate, warnings: list[str]) -> tuple[list[str], int, bool]:
        dns_names: list[str] = []
        try:
            ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
            dns_names = list(ext.value.get_values_for_type(x509.DNSName))
        except x509.ExtensionNotFound:
            pass
        except Exception as exc:
            warnings.append(f"subject_alternative_name: {exc}")

        wildcard_present = any(d.startswith("*.") for d in dns_names)
        return dns_names, len(dns_names), wildcard_present

    @staticmethod
    def _extract_basic_constraints(
        cert: x509.Certificate, warnings: list[str]
    ) -> tuple[bool, Optional[int]]:
        try:
            constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
            return constraints.ca, constraints.path_length
        except x509.ExtensionNotFound:
            return False, None
        except Exception as exc:
            warnings.append(f"basic_constraints: {exc}")
            return False, None

    @staticmethod
    def _extract_key_identifiers(
        cert: x509.Certificate, warnings: list[str]
    ) -> tuple[Optional[str], Optional[str]]:
        ski: Optional[str] = None
        aki: Optional[str] = None
        try:
            ski_ext = cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)
            ski = ski_ext.value.digest.hex()
        except x509.ExtensionNotFound:
            pass
        except Exception as exc:
            warnings.append(f"subject_key_identifier: {exc}")

        try:
            aki_ext = cert.extensions.get_extension_for_class(x509.AuthorityKeyIdentifier).value
            aki = aki_ext.key_identifier.hex() if aki_ext.key_identifier else None
        except x509.ExtensionNotFound:
            pass
        except Exception as exc:
            warnings.append(f"authority_key_identifier: {exc}")

        return ski, aki

    @staticmethod
    def _extract_fingerprint(
        cert: x509.Certificate,
        algorithm: hashes.HashAlgorithm,
        warning_label: str,
        warnings: list[str],
    ) -> str:
        try:
            return cert.fingerprint(algorithm).hex()
        except Exception as exc:
            warnings.append(f"{warning_label}: {exc}")
            return ""


def parse_certificate(
    cert_data: Union[bytes, str],
    encoding: CertEncoding = CertEncoding.AUTO,
    *,
    now: Optional[datetime] = None,
) -> ParsedCertificate:
    """Parse a single PEM- or DER-encoded X.509 certificate.

    Convenience wrapper around ``X509CertificateParser().parse(...)``.
    See :meth:`X509CertificateParser.parse` for parameter details.
    """
    return X509CertificateParser().parse(cert_data, encoding=encoding, now=now)


# ---------------------------------------------------------------------------
# Legacy ParsedCert and helpers for backward compatibility
# ---------------------------------------------------------------------------

import re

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


# Offline PSL snapshot, same configuration as ml.build_model_a_corpus_v2._EXTRACT
# so both paths agree on what the registrable domain is.
import tldextract

_TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


def _split_domain(domain: str) -> tuple[str, str, str]:
    """
    Returns (subdomain, sld, tld), PSL-aware: multi-part public suffixes
    split correctly ("paypal.co.uk" -> ("", "paypal", "co.uk"),
    "login.paypal.co.uk" -> ("login", "paypal", "co.uk")).

    Falls back to a naive last-dot split when the PSL yields no suffix
    (single-label names, raw IPs, unknown TLDs) so the return shape and
    behavior for those inputs match the previous implementation.
    """
    ext = _TLD_EXTRACT(domain)
    if ext.suffix and ext.domain:
        return (ext.subdomain, ext.domain, ext.suffix)

    parts = domain.split(".")
    if len(parts) == 1:
        return ("", domain, "")
    if len(parts) == 2:
        return ("", parts[0], parts[1])
    return (".".join(parts[:-2]), parts[-2], parts[-1])


def _parse_epoch(ts) -> Optional[datetime]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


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
        logger.warning(f"parse_certstream_message failed: {e}")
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
