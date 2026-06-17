# aws/lambda_handler.py

"""
AWS Lambda handler for CertSentinel.

Trigger: Kinesis stream record (CT log event)
Flow:
  Kinesis → Lambda → x509_parser → feature_builder
          → XGBoost inference → campaign_module
          → pivot_engine → DynamoDB → SNS
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger()
log.setLevel(logging.INFO)

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

HIGH_RISK_THRESHOLD   = 0.85
MEDIUM_RISK_THRESHOLD = 0.70

# ---------------------------------------------------------------------------
# Lazy imports (avoids cold start penalty for unused paths)
# ---------------------------------------------------------------------------

def _get_parser():
    from parsing.x509_parser import parse_certstream_message, parse_domain_string
    return parse_certstream_message, parse_domain_string

def _get_feature_builder():
    from features.feature_builder import build_features
    return build_features

def _get_dynamodb_client():
    from aws.dynamodb_client import DynamoDBClient
    return DynamoDBClient()

def _get_sns_client():
    from aws.sns_client import SNSClient
    return SNSClient()


# ---------------------------------------------------------------------------
# Record decoder
# ---------------------------------------------------------------------------

def _decode_kinesis_record(record: dict) -> Optional[dict]:
    """
    Decode base64 Kinesis record → dict.
    Returns None if decode fails.
    """
    try:
        raw = base64.b64decode(record["kinesis"]["data"]).decode("utf-8")
        return json.loads(raw)
    except Exception as e:
        log.warning(f"Failed to decode Kinesis record: {e}")
        return None


# ---------------------------------------------------------------------------
# Mock inference (swap with SageMaker endpoint later)
# ---------------------------------------------------------------------------

def _mock_xgboost_score(domain: str, features: dict) -> float:
    """
    Mock XGBoost inference.
    Returns float 0.0-1.0.
    Swap with:
        import boto3
        sm = boto3.client('sagemaker-runtime')
        response = sm.invoke_endpoint(
            EndpointName='certsentinel-xgboost',
            ContentType='application/json',
            Body=json.dumps(features)
        )
        return float(json.loads(response['Body'].read())['score'])
    """
    # Heuristic mock score based on key features
    score = 0.0
    score += features.get("tld_risk_score", 0) * 0.3
    score += features.get("edit_distance", 10) < 3 and 0.3 or 0.0
    score += features.get("brand_keyword_present", 0) * 0.2
    score += features.get("subdomain_depth", 0) > 2 and 0.2 or 0.0
    return round(min(score, 1.0), 4)


def _mock_transformer_score(domain: str) -> tuple[float, list[float]]:
    """
    Mock transformer lexical score + embedding.
    Swap with real SageMaker endpoint later.
    Returns (lexical_score, char_embedding[256])
    """
    import random
    rng = random.Random(hash(domain))
    score = rng.uniform(0.0, 1.0)
    embedding = [rng.gauss(0, 1) for _ in range(256)]
    return round(score, 4), embedding


def _parse_sqs_message(body: dict) -> Optional[ParsedCert]:
    from parsing.x509_parser import ParsedCert, _clean_domain, _split_domain
    domain = body.get("domain", "")
    cleaned = _clean_domain(domain)
    if not cleaned:
        return None
    
    subdomain, sld, tld = _split_domain(cleaned)
    
    not_before = None
    if body.get("not_before"):
        try:
            not_before = datetime.strptime(body["not_before"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except Exception:
            pass
            
    not_after = None
    if body.get("not_after"):
        try:
            not_after = datetime.strptime(body["not_after"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except Exception:
            pass

    return ParsedCert(
        domain=cleaned,
        all_domains=[cleaned],
        issuer_cn=body.get("cert_issuer"),
        not_before=not_before,
        not_after=not_after,
        validity_days=body.get("validity_days"),
        san_count=body.get("san_count", 0),
        wildcard=body.get("wildcard_present", False),
        tld=tld,
        sld=sld,
        subdomain=subdomain,
        domain_length=len(cleaned),
        label_count=cleaned.count(".") + 1,
        source="certstream",
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def process_domain(domain: str, cert_data: Optional[dict] = None) -> dict:
    """
    Run full pipeline for one domain.
    Returns enriched record dict.
    """
    parse_certstream, parse_domain = _get_parser()
    build_features = _get_feature_builder()

    # Parse
    if cert_data:
        if "cert_issuer" in cert_data or "ct_log" in cert_data:
            parsed = _parse_sqs_message(cert_data)
        else:
            parsed = parse_certstream(cert_data)
    else:
        parsed = parse_domain(domain)

    if parsed is None:
        return {"domain": domain, "status": "dropped"}

    # Features
    fv = build_features(domain=domain, parsed_cert=parsed)
    features = fv.to_dict()

    # Inference (mock → swap with SageMaker later)
    infra_score               = _mock_xgboost_score(domain, features)
    lexical_score, char_emb   = _mock_transformer_score(domain)

    # Fused risk
    risk_score = round((infra_score + lexical_score) / 2, 4)

    record = {
        "domain":        domain,
        "infra_score":   infra_score,
        "lexical_score": lexical_score,
        "risk_score":    risk_score,
        "char_embedding": char_emb,
        "features":      features,
        "timestamp":     datetime.now(tz=timezone.utc).isoformat(),
        "status":        "scored",
    }

    return record


# ---------------------------------------------------------------------------
# Alert routing
# ---------------------------------------------------------------------------

def _route_alert(record: dict, sns_client) -> None:
    """Route alert to correct SNS topic based on risk score."""
    score  = record.get("risk_score", 0)
    domain = record.get("domain", "")

    if score >= HIGH_RISK_THRESHOLD:
        sns_client.publish_high_risk(domain, score, record)
        log.info(f"HIGH RISK alert → {domain} ({score})")

    elif score >= MEDIUM_RISK_THRESHOLD:
        sns_client.publish_medium_risk(domain, score, record)
        log.info(f"MEDIUM RISK alert → {domain} ({score})")


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def handler(event: dict, context) -> dict:
    """
    Lambda entry point.

    Event structure (SQS trigger):
    {
        "Records": [
            {
                "body": "<JSON encoded body string>",
                ...
            }
        ]
    }
    """
    records      = event.get("Records", [])
    processed    = 0
    failed       = 0
    high_risk    = 0

    log.info(f"Processing {len(records)} SQS records...")

    # Lazy-load clients
    try:
        db  = _get_dynamodb_client()
        sns = _get_sns_client()
        use_aws = True
    except Exception as e:
        log.warning(f"AWS clients unavailable (local mode): {e}")
        use_aws = False

    for sqs_record in records:
        try:
            # Decode
            body_str = sqs_record.get("body", "")
            if not body_str:
                failed += 1
                continue
            cert_data = json.loads(body_str)

            # Extract domain
            domain = cert_data.get("domain", "")
            if not domain:
                failed += 1
                continue

            # Run pipeline
            result = process_domain(domain, cert_data)

            if result.get("status") == "dropped":
                continue

            # Store to DynamoDB
            if use_aws:
                db.put_domain(result)

            # Route alert
            if use_aws and result.get("risk_score", 0) >= MEDIUM_RISK_THRESHOLD:
                _route_alert(result, sns)
                high_risk += 1

            processed += 1
            log.info(
                f"[{result['risk_score']:.3f}] {domain}"
            )

        except Exception as e:
            log.error(f"Record processing failed: {e}")
            failed += 1

    summary = {
        "processed": processed,
        "failed":    failed,
        "high_risk": high_risk,
        "status":    "ok",
    }
    log.info(f"Batch complete: {summary}")
    return summary


# ---------------------------------------------------------------------------
# Local test harness
# ---------------------------------------------------------------------------

def _make_fake_sqs_event(domains: list[str]) -> dict:
    """Wrap domains in fake SQS event structure."""
    records = []
    for domain in domains:
        payload = {
            "timestamp":        datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "domain":           domain,
            "ct_log":           "argon2026h1",
            "ct_source":        "Google",
            "cert_issuer":      "Let's Encrypt Authority X3",
            "cert_serial":      "1234567890",
            "not_before":       "2026-06-16 10:00:00",
            "not_after":        "2026-09-16 10:00:00",
            "validity_days":    90,
            "san_count":        1,
            "wildcard_present": False,
            "is_letsencrypt":   True,
        }
        records.append({"body": json.dumps(payload)})
    return {"Records": records}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_domains = [
        "paypa1-secure-login.xyz",
        "amazon-verify-account.tk",
        "google.com",
        "login.microsoftonline.com",
        "netflix-billing-update.online",
        "github.com",
        "secure-appleid.apple.com.verify-login.ru",
    ]

    print("Running Lambda locally (no AWS)...\n")
    event = _make_fake_sqs_event(test_domains)
    result = handler(event, context=None)

    print(f"\nBatch result: {result}")

    # Also test process_domain directly
    print("\n--- Direct domain scoring ---")
    print(f"{'Domain':<45} {'infra':>6}  {'lexical':>7}  {'risk':>6}")
    print("-" * 70)
    for d in test_domains:
        r = process_domain(d)
        print(
            f"{d:<45} "
            f"{r.get('infra_score', 0):>6.3f}  "
            f"{r.get('lexical_score', 0):>7.3f}  "
            f"{r.get('risk_score', 0):>6.3f}"
        )