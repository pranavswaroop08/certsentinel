"""
Smoke test for parse_certificate on a live-style cert.

Originally a bare script (`from x509_parser import ...` + a hard-coded
sample_cert.pem read) that broke `pytest` collection. Rewritten as a
self-contained, collection-safe test: it generates its own certificate so it
needs no on-disk sample, and if an optional `sample_cert.pem` is present next
to this file it parses that too.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding

from parsing.x509_parser import parse_certificate

_HERE = os.path.dirname(os.path.abspath(__file__))
_SAMPLE = os.path.join(_HERE, "sample_cert.pem")


def _make_pem() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "live.example")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(timezone.utc) - timedelta(hours=1))
        .not_valid_after(datetime.now(timezone.utc) + timedelta(days=90))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("live.example")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(Encoding.PEM)


def test_parse_generated_live_cert():
    parsed = parse_certificate(_make_pem())
    d = parsed.to_dict()
    assert d["subject_cn"] == "live.example"
    assert "live.example" in d["san_domains"]
    assert d["public_key_type"] == "EC"
    assert isinstance(d["not_before"], str)  # ISO-8601


def test_parse_sample_pem_if_present():
    if not os.path.exists(_SAMPLE):
        pytest.skip("no sample_cert.pem alongside the test (optional)")
    with open(_SAMPLE, "rb") as f:
        parsed = parse_certificate(f.read())
    assert parsed.fingerprint_sha256  # parsed to a real cert
