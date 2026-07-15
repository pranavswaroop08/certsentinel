"""
tests/test_x509_parser.py
==========================

Unit test suite for ``parsing/x509_parser.py``.

All test certificates are generated in-memory with ``cryptography``'s
``CertificateBuilder`` — no network access, no real CA material.

Determinism: any test asserting on ``hours_since_issuance`` or
``validity_days`` uses a fixed ``FIXED_NOW`` reference timestamp passed
via ``parser.parse(..., now=FIXED_NOW)`` rather than the real wall clock,
so results don't depend on how long the test took to run. See
``X509CertificateParser.parse``'s ``now`` parameter.
"""

from __future__ import annotations

import datetime as dt

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

import parsing.x509_parser as x509_parser_module
from parsing.x509_parser import (
    CertEncoding,
    CertificateDecodingError,
    CertificateLoadError,
    X509CertificateParser,
    parse_certificate,
)

UTC = dt.timezone.utc

# Fixed reference timestamp for all determinism-sensitive tests (item 3).
FIXED_NOW = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Certificate-building helpers
# ---------------------------------------------------------------------------
def _rsa_key(size: int = 2048) -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=size)


def _ec_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def _name(cn: str | None = None, o: str | None = None, c: str | None = None) -> x509.Name:
    attrs = []
    if cn is not None:
        attrs.append(x509.NameAttribute(NameOID.COMMON_NAME, cn))
    if o is not None:
        attrs.append(x509.NameAttribute(NameOID.ORGANIZATION_NAME, o))
    if c is not None:
        attrs.append(x509.NameAttribute(NameOID.COUNTRY_NAME, c))
    return x509.Name(attrs)


def build_certificate(
    *,
    subject_cn: str | None = "paypa1-secure.com",
    subject_o: str | None = None,
    subject_c: str | None = None,
    issuer_cn: str | None = "Test Issuing CA",
    issuer_o: str | None = "Acme Test CA",
    issuer_c: str | None = None,
    san_dns_names: list[str] | None = None,
    self_signed: bool = False,
    key=None,
    not_before: dt.datetime | None = None,
    not_after: dt.datetime | None = None,
    is_ca: bool = False,
    add_san: bool = True,
    add_basic_constraints: bool = True,
    add_ski_aki: bool = True,
) -> x509.Certificate:
    """Build a single (possibly self-signed) certificate.

    ``not_before``/``not_after`` default to a window anchored on the real
    wall clock *only* when the caller doesn't care about exact validity
    values (e.g. testing issuer fields or key metadata). Any test that
    asserts on ``hours_since_issuance`` or ``validity_days`` passes
    explicit fixed timestamps instead — see ``FIXED_NOW`` above.
    """
    subject_key = key or _rsa_key()
    issuer_key = subject_key if self_signed else _rsa_key()

    subject = _name(cn=subject_cn, o=subject_o, c=subject_c)
    issuer = subject if self_signed else _name(cn=issuer_cn, o=issuer_o, c=issuer_c)

    now = dt.datetime.now(UTC)
    nb = not_before or (now - dt.timedelta(days=1))
    na = not_after or (now + dt.timedelta(days=89))

    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(subject_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(nb)
        .not_valid_after(na)
    )

    if san_dns_names is None:
        san_dns_names = [subject_cn] if (add_san and subject_cn) else []
    if add_san and san_dns_names:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName(d) for d in san_dns_names]),
            critical=False,
        )

    if add_basic_constraints:
        builder = builder.add_extension(
            x509.BasicConstraints(ca=is_ca, path_length=None if not is_ca else 0),
            critical=True,
        )

    if add_ski_aki:
        builder = builder.add_extension(
            x509.SubjectKeyIdentifier.from_public_key(subject_key.public_key()), critical=False
        )
        if not self_signed:
            builder = builder.add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()),
                critical=False,
            )

    return builder.sign(issuer_key, hashes.SHA256())


def build_certificate_with_empty_san() -> x509.Certificate:
    """A certificate carrying a SubjectAlternativeName extension whose
    GeneralNames sequence is present but contains zero entries — distinct
    from "no SAN extension at all". Cryptography permits constructing and
    signing this even though it's a CA/Browser-Forum-noncompliant
    certificate; CT logs accept syntactically-unusual submissions, so the
    parser must handle it without raising (item 6)."""
    key = _rsa_key()
    name = _name(cn="no-san-entries.example.com")
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(FIXED_NOW - dt.timedelta(days=1))
        .not_valid_after(FIXED_NOW + dt.timedelta(days=89))
        .add_extension(x509.SubjectAlternativeName([]), critical=False)
        .sign(key, hashes.SHA256())
    )


def to_pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


def to_der(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.DER)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def parser() -> X509CertificateParser:
    return X509CertificateParser()


@pytest.fixture()
def basic_cert():
    return build_certificate(
        subject_cn="paypa1-secure.com",
        san_dns_names=["paypa1-secure.com", "www.paypa1-secure.com"],
        issuer_cn="R3",
        issuer_o="Let's Encrypt",
    )


# ---------------------------------------------------------------------------
# PEM parsing
# ---------------------------------------------------------------------------
class TestPemParsing:
    def test_parses_pem_bytes(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert "paypa1-secure.com" in parsed.san_domains

    def test_parses_pem_string(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert).decode("ascii"))
        assert parsed.san_count == 2

    def test_module_level_function(self, basic_cert):
        parsed = parse_certificate(to_pem(basic_cert))
        assert parsed.fingerprint_sha256


# ---------------------------------------------------------------------------
# DER parsing
# ---------------------------------------------------------------------------
class TestDerParsing:
    def test_parses_der_bytes(self, parser, basic_cert):
        parsed = parser.parse(to_der(basic_cert))
        assert parsed.san_count == 2

    def test_explicit_der_encoding(self, parser, basic_cert):
        parsed = parser.parse(to_der(basic_cert), encoding=CertEncoding.DER)
        assert parsed.san_count == 2

    def test_explicit_pem_encoding(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert), encoding=CertEncoding.PEM)
        assert parsed.san_count == 2

    def test_explicit_mismatched_encoding_raises(self, parser, basic_cert):
        # DER bytes explicitly told "this is PEM" must fail outright —
        # AUTO mode is the only path allowed to fall back to the other
        # encoding.
        with pytest.raises(CertificateLoadError):
            parser.parse(to_der(basic_cert), encoding=CertEncoding.PEM)


# ---------------------------------------------------------------------------
# Item 8: PEM and DER must produce fully equivalent metadata, not just a
# matching fingerprint.
# ---------------------------------------------------------------------------
class TestPemDerEquivalence:
    def test_pem_and_der_produce_identical_parsed_metadata(self, parser, basic_cert):
        pem_bytes = to_pem(basic_cert)
        der_bytes = to_der(basic_cert)
        parsed_from_pem = parser.parse(pem_bytes, now=FIXED_NOW)
        parsed_from_der = parser.parse(der_bytes, now=FIXED_NOW)
        # Same underlying bytes, same injected reference time -> every
        # field, including the time-derived ones, must match exactly.
        assert parsed_from_pem.to_dict() == parsed_from_der.to_dict()

    def test_module_function_pem_and_der_agree(self, basic_cert):
        parsed_pem = parse_certificate(to_pem(basic_cert), now=FIXED_NOW)
        parsed_der = parse_certificate(to_der(basic_cert), now=FIXED_NOW)
        assert parsed_pem.fingerprint_sha256 == parsed_der.fingerprint_sha256
        assert parsed_pem.san_domains == parsed_der.san_domains


# ---------------------------------------------------------------------------
# Core attributes
# ---------------------------------------------------------------------------
class TestCoreAttributes:
    def test_version_is_v3(self, parser, basic_cert):
        assert parser.parse(to_pem(basic_cert)).version == 3

    def test_serial_number_round_trips(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert int(parsed.serial_number) == basic_cert.serial_number

    def test_issuer_fields(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert parsed.issuer_cn == "R3"
        assert parsed.issuer_org == "Let's Encrypt"

    def test_subject_common_name(self, parser, basic_cert):
        assert parser.parse(to_pem(basic_cert)).subject_cn == "paypa1-secure.com"

    def test_signature_algorithm_is_single_friendly_string(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert parsed.signature_algorithm == "sha256WithRSAEncryption"

    def test_country_and_org_fields(self, parser):
        cert = build_certificate(
            subject_cn="example.com", subject_o="Example Org", subject_c="IN",
            issuer_cn="Example CA", issuer_o="Example CA Org", issuer_c="US",
        )
        parsed = parser.parse(to_pem(cert))
        assert parsed.subject_country == "IN"
        assert parsed.subject_org == "Example Org"
        assert parsed.issuer_country == "US"
        assert parsed.issuer_org == "Example CA Org"


# ---------------------------------------------------------------------------
# Item 3: deterministic, fixed-clock validity / freshness tests.
# ---------------------------------------------------------------------------
class TestDeterministicValidity:
    def test_validity_days_is_exact(self, parser):
        not_before = FIXED_NOW
        not_after = FIXED_NOW + dt.timedelta(days=89)
        cert = build_certificate(not_before=not_before, not_after=not_after)
        parsed = parser.parse(to_pem(cert), now=FIXED_NOW)
        assert parsed.validity_days == 89

    def test_hours_since_issuance_is_exact(self, parser):
        not_before = FIXED_NOW - dt.timedelta(hours=2)
        not_after = FIXED_NOW + dt.timedelta(days=90)
        cert = build_certificate(not_before=not_before, not_after=not_after)
        parsed = parser.parse(to_pem(cert), now=FIXED_NOW)
        assert parsed.hours_since_issuance == 2.0

    def test_hours_since_issuance_for_minutes_old_certificate(self, parser):
        # The scenario the example program demonstrates: a cert issued
        # 4 minutes before the reference time.
        not_before = FIXED_NOW - dt.timedelta(minutes=4)
        cert = build_certificate(not_before=not_before, not_after=FIXED_NOW + dt.timedelta(days=89))
        parsed = parser.parse(to_pem(cert), now=FIXED_NOW)
        assert parsed.hours_since_issuance == pytest.approx(4 / 60, abs=1e-12)

    def test_expired_certificate_validity_window_is_exact(self, parser):
        not_before = FIXED_NOW - dt.timedelta(days=400)
        not_after = FIXED_NOW - dt.timedelta(days=300)
        cert = build_certificate(not_before=not_before, not_after=not_after)
        parsed = parser.parse(to_pem(cert), now=FIXED_NOW)
        assert parsed.validity_days == 100
        assert parsed.not_after < FIXED_NOW

    def test_default_now_is_used_when_not_supplied(self, parser, basic_cert):
        # Production callers don't pass `now` -- confirm the default
        # (real wall clock) still produces a sane, recent value.
        parsed = parser.parse(to_pem(basic_cert))
        assert parsed.hours_since_issuance is not None
        assert -1.0 < parsed.hours_since_issuance < 48.0


# ---------------------------------------------------------------------------
# Item 2: dedicated wildcard certificate test.
# ---------------------------------------------------------------------------
class TestWildcardCertificate:
    def test_wildcard_paypa1_secure_login_domain(self, parser):
        """Mirrors the domain used in example_usage.py: a wildcard SAN
        entry for a typosquat-style phishing domain. This validates one
        of the actual feature inputs feature_builder.py reads
        (`wildcard_present`, `san_count`)."""
        cert = build_certificate(
            subject_cn="paypa1-secure-login.com",
            san_dns_names=["*.paypa1-secure-login.com", "paypa1-secure-login.com"],
        )
        parsed = parser.parse(to_pem(cert))
        assert parsed.wildcard_present is True
        assert parsed.san_count == 2
        assert "*.paypa1-secure-login.com" in parsed.san_domains

    def test_no_wildcard(self, parser, basic_cert):
        assert parser.parse(to_pem(basic_cert)).wildcard_present is False

    def test_multiple_lookalike_sans_without_wildcard(self, parser):
        cert = build_certificate(
            subject_cn="paypa1-login.com",
            san_dns_names=["paypa1-login.com", "paypa1-update.net", "paypa1-secure.org"],
        )
        parsed = parser.parse(to_pem(cert))
        assert parsed.san_count == 3
        assert parsed.wildcard_present is False
        assert set(parsed.san_domains) == {"paypa1-login.com", "paypa1-update.net", "paypa1-secure.org"}


# ---------------------------------------------------------------------------
# Item 6: SAN extension present but with zero DNS entries.
# ---------------------------------------------------------------------------
class TestEmptySanExtension:
    def test_san_extension_present_with_zero_entries(self, parser):
        cert = build_certificate_with_empty_san()
        parsed = parser.parse(to_pem(cert), now=FIXED_NOW)
        assert parsed.san_count == 0
        assert parsed.wildcard_present is False
        assert parsed.san_domains == []
        # No SAN entries AND no subject CN is configured on this fixture's
        # subject (it has a CN, so no "no extractable hostname" warning;
        # this just confirms it parses without raising).
        assert parsed.subject_cn == "no-san-entries.example.com"


# ---------------------------------------------------------------------------
# Item 5: Subject CN fallback behavior — locks in the parser's actual
# (no-fallback) design: san_domains and subject_cn are reported as
# separate, independent facts. The parser does not synthesize a merged
# "domains" list with a SAN-preferred-over-CN policy; that decision
# belongs to feature_builder.py.
# ---------------------------------------------------------------------------
class TestSubjectCnFallbackBehavior:
    def test_cn_only_certificate_has_empty_san_domains_and_populated_cn(self, parser):
        cert = build_certificate(subject_cn="legacy-only-cn.example.com", add_san=False)
        parsed = parser.parse(to_pem(cert))
        assert parsed.subject_cn == "legacy-only-cn.example.com"
        assert parsed.san_domains == []
        assert parsed.san_count == 0
        # No fallback is performed, so there's nothing to warn about here
        # (contrast with the no-CN-and-no-SAN case below).
        assert parsed.parsing_warnings == []

    def test_no_san_and_no_cn_produces_explicit_warning(self, parser):
        cert = build_certificate(subject_cn=None, add_san=False, add_ski_aki=False)
        parsed = parser.parse(to_pem(cert))
        assert parsed.san_domains == []
        assert parsed.subject_cn is None
        assert any("no extractable hostname" in w for w in parsed.parsing_warnings)


# ---------------------------------------------------------------------------
# Item 4: self-signed certificates.
#
# NOTE: `is_self_signed` was deliberately removed from ParsedCertificate
# during the lean refactor (it wasn't on the retained-fields list), so
# these tests don't assert on that field — re-adding it would reintroduce
# removed complexity. Instead they lock in that self-signed certs still
# parse cleanly using the fields that *do* exist: a self-signed cert's
# issuer_cn/issuer_org equal its subject_cn/subject_org, while a
# CA-issued leaf's do not.
# ---------------------------------------------------------------------------
class TestSelfSigned:
    def test_self_signed_certificate_has_matching_issuer_and_subject(self, parser):
        cert = build_certificate(
            subject_cn="root.local",
            subject_o="Root Test Org",
            self_signed=True,
            is_ca=True,
            add_san=False,
        )
        parsed = parser.parse(to_pem(cert))
        assert parsed.issuer_cn == parsed.subject_cn == "root.local"
        assert parsed.issuer_org == parsed.subject_org == "Root Test Org"
        assert parsed.is_ca is True
        assert parsed.fingerprint_sha256 != ""

    def test_ca_issued_leaf_has_distinct_issuer_and_subject(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert parsed.issuer_cn != parsed.subject_cn


# ---------------------------------------------------------------------------
# Basic Constraints / SKI / AKI
# ---------------------------------------------------------------------------
class TestExtensions:
    def test_basic_constraints_ca_true(self, parser):
        cert = build_certificate(self_signed=True, is_ca=True, add_san=False)
        assert parser.parse(to_pem(cert)).is_ca is True

    def test_basic_constraints_leaf_false(self, parser, basic_cert):
        assert parser.parse(to_pem(basic_cert)).is_ca is False

    def test_basic_constraints_absent_defaults_false(self, parser):
        cert = build_certificate(add_basic_constraints=False)
        assert parser.parse(to_pem(cert)).is_ca is False

    def test_subject_key_identifier_present(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        assert parsed.subject_key_identifier
        assert len(parsed.subject_key_identifier) > 0

    def test_authority_key_identifier_present_for_ca_signed_cert(self, parser, basic_cert):
        assert parser.parse(to_pem(basic_cert)).authority_key_identifier is not None

    def test_authority_key_identifier_absent_for_self_signed(self, parser):
        cert = build_certificate(self_signed=True, add_ski_aki=True)
        assert parser.parse(to_pem(cert)).authority_key_identifier is None


# ---------------------------------------------------------------------------
# Public key metadata
# ---------------------------------------------------------------------------
class TestPublicKeyMetadata:
    def test_rsa_key_metadata(self, parser):
        cert = build_certificate(key=_rsa_key(2048))
        parsed = parser.parse(to_pem(cert))
        assert parsed.public_key_type == "RSA"
        assert parsed.public_key_size == 2048

    def test_ec_key_metadata(self, parser):
        cert = build_certificate(key=_ec_key())
        parsed = parser.parse(to_pem(cert))
        assert parsed.public_key_type == "EC"
        assert parsed.public_key_size == 256


# ---------------------------------------------------------------------------
# Item 7: malformed / edge-case input handling.
# ---------------------------------------------------------------------------
class TestMalformedInput:
    def test_empty_bytes_raises_decoding_error(self, parser):
        with pytest.raises(CertificateDecodingError):
            parser.parse(b"")

    def test_empty_string_raises_decoding_error(self, parser):
        with pytest.raises(CertificateDecodingError):
            parser.parse("")

    def test_none_raises_decoding_error(self, parser):
        with pytest.raises(CertificateDecodingError):
            parser.parse(None)  # type: ignore[arg-type]

    def test_wrong_type_raises_decoding_error(self, parser):
        with pytest.raises(CertificateDecodingError):
            parser.parse(12345)  # type: ignore[arg-type]

    def test_literal_not_a_certificate_bytes_raises_load_error(self, parser):
        with pytest.raises(CertificateLoadError):
            parser.parse(b"not a certificate")

    def test_garbage_der_raises_load_error(self, parser):
        with pytest.raises(CertificateLoadError):
            parser.parse(b"\x00\x01\x02\x03not-a-real-certificate\xff\xfe")

    def test_truncated_certificate_bytes_raise_load_error(self, parser, basic_cert):
        with pytest.raises(CertificateLoadError):
            parser.parse(to_pem(basic_cert)[:120])
        with pytest.raises(CertificateLoadError):
            parser.parse(to_der(basic_cert)[:50])

    def test_module_function_propagates_load_error(self):
        with pytest.raises(CertificateLoadError):
            parse_certificate(b"definitely not a certificate")


# ---------------------------------------------------------------------------
# Output shape: plain facts only, no consumer-specific shaping.
# ---------------------------------------------------------------------------
class TestOutputShape:
    def test_to_dict_is_json_shaped(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        d = parsed.to_dict()
        assert d["fingerprint_sha256"] == parsed.fingerprint_sha256
        assert isinstance(d["not_before"], str)  # ISO-8601, not datetime

    def test_no_graph_feature_or_legacy_methods_exist(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        for removed_attr in ("infra_node_id", "to_feature_dict", "to_legacy_stage1_dict", "get_domains"):
            assert not hasattr(parsed, removed_attr)

    def test_no_derived_or_speculative_fields_exist(self, parser, basic_cert):
        parsed = parser.parse(to_pem(basic_cert))
        # Semantic/derived judgments belong in feature_builder, not the parser.
        # (path_length is a raw BasicConstraints field and IS exposed — see the
        # field-set test below.)
        for removed_attr in (
            "issuer_is_letsencrypt", "is_self_signed", "is_precertificate",
            "embedded_sct_count", "key_usage", "extended_key_usage",
            "public_key_sha256", "sha1_fingerprint", "wildcard_domains",
            "is_expired", "is_not_yet_valid", "domains",
        ):
            assert not hasattr(parsed, removed_attr)

    def test_exactly_the_specified_field_set(self, parser, basic_cert):
        # Contract test: the parser emits EXACTLY these raw-fact fields. Any
        # add/remove is a deliberate schema change and must update this set
        # (kept in sync with parsing.x509_parser.ParsedCertificate).
        parsed = parser.parse(to_pem(basic_cert))
        expected_fields = {
            "fingerprint_sha256", "fingerprint_sha1", "serial_number", "version",
            "issuer_dn", "issuer_cn", "issuer_org", "issuer_ou",
            "issuer_country", "issuer_state", "issuer_locality",
            "subject_dn", "subject_cn", "subject_org", "subject_ou",
            "subject_country", "subject_state", "subject_locality",
            "not_before", "not_after",
            "validity_days", "hours_since_issuance",
            "san_domains", "san_count", "wildcard_present",
            "public_key_algorithm", "public_key_type", "public_key_size", "public_key_curve",
            "signature_algorithm", "signature_hash_algorithm",
            "is_ca", "path_length",
            "subject_key_identifier", "authority_key_identifier",
            "parsing_warnings",
        }
        assert set(parsed.to_dict().keys()) == expected_fields


# ---------------------------------------------------------------------------
# Item 11: public API stability — external modules should only need
# `parse_certificate`, `ParsedCertificate`, `CertEncoding`, and the two
# exception types. `X509CertificateParser` is an implementation detail.
# ---------------------------------------------------------------------------
class TestPublicApiSurface:
    def test_all_is_exactly_the_stable_surface(self):
        assert set(x509_parser_module.__all__) == {
            "CertEncoding",
            "X509ParserError",
            "CertificateDecodingError",
            "CertificateLoadError",
            "ParsedCertificate",
            "parse_certificate",
        }

    def test_internal_parser_class_is_not_advertised_in_all(self):
        assert "X509CertificateParser" not in x509_parser_module.__all__