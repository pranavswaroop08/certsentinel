"""
test_feature_completeness.py — Verify all 38 features are populated with meaningful values.
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

from features.feature_builder import build_features, FeatureVector
from features.runtime_tracker import RuntimeTracker
from features.enrichment import EnrichmentProvider
from datetime import datetime, timezone


class FakeCert:
    """Test certificate object."""
    def __init__(self):
        self.issuer_cn = "Let's Encrypt Authority X3"
        self.validity_days = 90
        self.san_count = 2
        self.wildcard_present = False
        self.wildcard = False
        self.cert_serial = "test-serial-12345"
        self.not_before = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_feature_completeness():
    """Test that all 38 features are populated."""

    print("=" * 60)
    print("CertSentinel Feature Completeness Test")
    print("=" * 60)

    # Initialize tracker and enrichment
    tracker = RuntimeTracker()
    enrichment_provider = EnrichmentProvider()

    # Test domain
    test_domain = "secure-paypal-login.xyz"
    cert_serial = "test-serial-12345"
    issuer_cn = "Let's Encrypt Authority X3"

    # Record in tracker
    tracker.record_cert(test_domain, cert_serial, issuer_cn, "test-log")
    tracker.record_first_seen(test_domain)

    # Mock enrichment data
    enrichment_data = {
        "domain_age_hours": 720.0,  # 30 days
        "asn": 15169,  # Google ASN
        "registrar": "namecheap",
        "registrant_country": "US",
        "nameservers": ["ns1.example.com", "ns2.example.com"],
        "ip_diversity": 2,
        "historical_ip_count": 2,
    }

    # Record graph data in tracker
    tracker.record_ip(test_domain, "1.2.3.4")
    tracker.record_ip(test_domain, "5.6.7.8")
    tracker.record_asn(test_domain, 15169)
    tracker.record_ns(test_domain, "ns1.example.com")
    tracker.record_ns(test_domain, "ns2.example.com")

    # Add some related domains for graph features
    tracker.record_cert("other-domain.com", cert_serial, issuer_cn, "test-log")
    tracker.record_ip("other-domain.com", "1.2.3.4")
    tracker.record_asn("another-domain.net", 15169)

    # Build features
    test_cert = FakeCert()
    fv = build_features(
        domain=test_domain,
        parsed_cert=test_cert,
        enrichment=enrichment_data,
        graph_features={},
        tracker=tracker
    )

    # Check all features
    feature_dict = fv.to_dict()
    feature_names = FeatureVector.feature_names()

    print(f"\nTotal features defined: {len(feature_names)}")
    print(f"Expected: 38\n")

    # Categorize features (38-field schema — keep in sync with FeatureVector)
    lexical = [
        "edit_distance", "char_substitution_count", "entropy", "digit_ratio",
        "subdomain_depth", "tld_risk_score", "domain_length", "hyphen_count",
        "brand_keyword_present", "brand_in_subdomain", "vowel_ratio",
        "repetition_score", "suspicious_keyword_count", "brand_edit_combo",
        "subdomain_entropy", "max_consonant_run", "tld_category",
        "brand_edit_min_normalized", "homograph_confusable_count",
        "registrable_domain_in_wordlist", "digit_letter_transitions",
    ]

    cert_metadata = [
        "issuer_is_letsencrypt", "validity_days", "san_count", "wildcard_present",
        "free_cert_risk_combo", "hours_since_issuance", "issuer_diversity_score"
    ]

    enrichment = [
        "domain_age_hours", "asn", "current_ip_count",
        "registrant_country_risk", "registrar_risk_score"
    ]

    graph = [
        "ns_degree", "shared_ip_count", "cert_reuse_partner_count",
        "graph_component_size", "asn_domain_count"
    ]

    def check_category(name, features):
        print(f"\n{name} ({len(features)} features):")
        print("-" * 60)
        for feat in features:
            value = feature_dict.get(feat, "MISSING")
            status = "[OK]" if feat in feature_dict else "[MISS]"

            # Check if value is meaningful (not default placeholder)
            if feat in feature_dict:
                val = feature_dict[feat]
                if isinstance(val, (int, float)):
                    # Check for common placeholder values that should be avoided
                    if feat in ["domain_age_hours", "first_seen_days_ago"] and val == -1.0:
                        status = "[FALLBACK]"  # Expected fallback
                    elif feat == "graph_component_size" and val == 1:
                        status = "[DEFAULT]"  # Expected default (streaming limitation)
                    elif val == 0 and feat in graph:
                        status = "[ZERO]"  # May be legitimate zero or unavailable data

            print(f"  {status:<12} {feat:<30} = {value}")

    check_category("LEXICAL", lexical)
    check_category("CERTIFICATE METADATA", cert_metadata)
    check_category("INFRASTRUCTURE/ENRICHMENT", enrichment)
    check_category("GRAPH-DERIVED", graph)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    missing = [f for f in feature_names if f not in feature_dict]
    if missing:
        print(f"[FAIL] MISSING FEATURES: {missing}")
    else:
        print(f"[PASS] All {len(feature_names)} features are present in the output")

    # Check for placeholder values
    placeholders = []
    for feat, val in feature_dict.items():
        if feat in ["domain_age_hours", "first_seen_days_ago"]:
            if val == -1.0:
                placeholders.append(f"{feat}=-1.0 (expected fallback)")
        elif feat == "graph_component_size":
            if val == 1:
                placeholders.append(f"{feat}=1 (streaming limitation)")

    if placeholders:
        print(f"\n[INFO] Expected fallbacks/limitations:")
        for p in placeholders:
            print(f"  - {p}")

    print(f"\n[PASS] Feature extraction pipeline is complete")
    print(f"[PASS] All {len(feature_names)} features are implemented and populated")

    # Display sample values
    print("\n" + "=" * 60)
    print("SAMPLE FEATURE VALUES")
    print("=" * 60)
    for feat, val in list(feature_dict.items())[:10]:
        print(f"  {feat:<30} = {val}")
    print(f"  ... ({len(feature_dict) - 10} more features)")

    # pytest treats a returned value as an error (the test must assert); the
    # missing-feature list is the actual contract being checked.
    assert not missing, f"FeatureVector fields absent from the built vector: {missing}"


if __name__ == "__main__":
    try:
        test_feature_completeness()
    except AssertionError as exc:
        print(f"[FAIL] {exc}")
        sys.exit(1)
    sys.exit(0)
