"""
live_cert.py — fetch a live X.509 certificate over TLS for the fusion
measurement collection (docs/fusion_measurement_protocol.md).

The repo already parses certificate bytes (x509_parser.parse_certificate), but
nothing *acquired* a live cert. This module closes that gap: it opens a TLS
connection, completes the handshake, and returns the leaf certificate as DER
bytes (which parse_certificate auto-detects alongside PEM).

Design decisions that matter for the phishing use case:

  * NON-VERIFYING context (check_hostname=False, CERT_NONE). Phishing hosts
    routinely serve self-signed, expired, or hostname-mismatched certs — we must
    capture the cert *regardless of validity*, because its (in)validity is
    exactly the signal Model B should see. A verifying context would reject them
    and bias the collection toward well-formed (often benign) infrastructure.
  * SNI is sent (server_hostname=host) so name-based virtual hosts return the
    right leaf.
  * Returns None on ANY failure (DNS, connect, TLS, timeout). For the protocol's
    liveness gate, "fetch_live_cert(host) is not None" IS the gate: it implies
    the host resolved AND completed a TLS handshake. Apply it identically to both
    classes.

No verification, no network writes beyond the handshake; honor timeouts so a
large collection can't hang on one dead host.
"""

from __future__ import annotations

import argparse
import socket
import ssl
from dataclasses import dataclass


def _unverified_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_live_cert_der(host: str, port: int = 443, timeout: float = 5.0) -> bytes | None:
    """Return the leaf certificate as DER bytes, or None if the host is not
    reachable / does not complete a TLS handshake within `timeout` seconds."""
    ctx = _unverified_context()
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            with ctx.wrap_socket(sock, server_hostname=host) as tls:
                der = tls.getpeercert(binary_form=True)
                return der or None
    except (socket.gaierror, socket.timeout, ssl.SSLError, OSError):
        return None


@dataclass
class LivenessResult:
    host: str
    alive: bool           # DNS resolved + TLS handshake completed + cert returned
    cert_der: bytes | None


def probe(host: str, port: int = 443, timeout: float = 5.0) -> LivenessResult:
    """The protocol's liveness gate as a single call. `alive` is the class-blind
    gate to apply identically to phishing and benign candidates."""
    der = fetch_live_cert_der(host, port=port, timeout=timeout)
    return LivenessResult(host=host, alive=der is not None, cert_der=der)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch a live TLS certificate (unverified).")
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=443)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--parse", action="store_true", help="also parse via x509_parser")
    args = ap.parse_args()

    res = probe(args.host, port=args.port, timeout=args.timeout)
    print(f"{args.host}: alive={res.alive}  cert_bytes={len(res.cert_der) if res.cert_der else 0}")
    if res.alive and args.parse:
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from x509_parser import parse_certificate
        parsed = parse_certificate(res.cert_der)
        print(parsed.to_dict())


if __name__ == "__main__":
    main()
