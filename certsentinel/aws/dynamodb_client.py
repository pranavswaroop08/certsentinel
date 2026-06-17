
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TABLE_NAME  = os.getenv("DYNAMODB_TABLE", "CertSentinel-Domains")
REGION      = os.getenv("AWS_REGION", "ap-south-1")
TTL_DAYS    = 30


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class DynamoDBClient:
    """
    Wrapper around DynamoDB for CertSentinel domain records.
    """

    def __init__(
        self,
        table_name: str = TABLE_NAME,
        region: str = REGION,
    ) -> None:
        self.table_name = table_name
        self.dynamodb   = boto3.resource("dynamodb", region_name=region)
        self.table      = self.dynamodb.Table(table_name)
        log.info(f"DynamoDB client → {table_name} ({region})")

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def put_domain(self, record: dict) -> bool:
        """
        Write a scored domain record to DynamoDB.
        Auto-sets TTL to 30 days from now.
        """
        try:
            ttl = int(
                (datetime.now(tz=timezone.utc) + timedelta(days=TTL_DAYS))
                .timestamp()
            )

            item = {
                "domain":        record.get("domain", ""),
                "timestamp":     record.get("timestamp", datetime.now(tz=timezone.utc).isoformat()),
                "infra_score":   str(record.get("infra_score", "")),
                "lexical_score": str(record.get("lexical_score", "")),
                "risk_score":    str(record.get("risk_score", "")),
                "campaign_id":   record.get("campaign_id", ""),
                "cluster_id":    str(record.get("cluster_id", "")),
                "status":        record.get("status", "scored"),
                "ttl":           ttl,
            }

            # Store top SHAP drivers if present
            if "top_shap" in record:
                item["top_shap"] = json.dumps(record["top_shap"])

            # Store features summary (not full vector — too large)
            if "features" in record:
                summary_keys = [
                    "entropy", "edit_distance", "tld_risk_score",
                    "brand_keyword_present", "subdomain_depth",
                    "domain_length", "char_substitution_count"
                ]
                item["feature_summary"] = json.dumps({
                    k: record["features"].get(k)
                    for k in summary_keys
                })

            self.table.put_item(Item=item)
            log.debug(f"DynamoDB put: {item['domain']}")
            return True

        except ClientError as e:
            log.error(f"DynamoDB put_item failed: {e}")
            return False

    def put_campaign(self, campaign: dict) -> bool:
        """Write a campaign record to DynamoDB."""
        try:
            item = {
                "domain":      f"CAMPAIGN#{campaign['campaign_id']}",
                "timestamp":   campaign.get("first_seen", ""),
                "campaign_id": campaign["campaign_id"],
                "size":        str(campaign.get("size", 0)),
                "ips":         json.dumps(campaign.get("ips", [])),
                "asns":        json.dumps(campaign.get("asns", [])),
                "ns":          json.dumps(campaign.get("ns", [])),
                "risk_score":  str(campaign.get("risk_score", "")),
                "growth_rate": str(campaign.get("growth_rate", "")),
                "domains":     json.dumps(campaign.get("domains", [])[:50]),
                "ttl": int(
                    (datetime.now(tz=timezone.utc) + timedelta(days=TTL_DAYS))
                    .timestamp()
                ),
            }
            self.table.put_item(Item=item)
            log.info(f"Campaign stored: {campaign['campaign_id'][:8]}")
            return True

        except ClientError as e:
            log.error(f"DynamoDB campaign put failed: {e}")
            return False

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_domain(self, domain: str, timestamp: str) -> Optional[dict]:
        """Fetch a single domain record."""
        try:
            response = self.table.get_item(
                Key={"domain": domain, "timestamp": timestamp}
            )
            return response.get("Item")
        except ClientError as e:
            log.error(f"DynamoDB get_item failed: {e}")
            return None

    def query_domain_history(
        self,
        domain: str,
        limit: int = 10,
    ) -> list[dict]:
        """Fetch all records for a domain (sorted by timestamp)."""
        try:
            response = self.table.query(
                KeyConditionExpression=Key("domain").eq(domain),
                Limit=limit,
                ScanIndexForward=False,
            )
            return response.get("Items", [])
        except ClientError as e:
            log.error(f"DynamoDB query failed: {e}")
            return []

    def query_high_risk(
        self,
        min_score: float = 0.85,
        limit: int = 100,
    ) -> list[dict]:
        """
        Scan for high-risk domains.
        Note: Scan = expensive. Add GSI on risk_score for production.
        """
        try:
            response = self.table.scan(
                FilterExpression="risk_score >= :score",
                ExpressionAttributeValues={":score": str(min_score)},
                Limit=limit,
            )
            return response.get("Items", [])
        except ClientError as e:
            log.error(f"DynamoDB scan failed: {e}")
            return []

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_domain(self, domain: str, timestamp: str) -> bool:
        """Delete a domain record."""
        try:
            self.table.delete_item(
                Key={"domain": domain, "timestamp": timestamp}
            )
            return True
        except ClientError as e:
            log.error(f"DynamoDB delete failed: {e}")
            return False

    # ------------------------------------------------------------------
    # Table management
    # ------------------------------------------------------------------

    @staticmethod
    def create_table(region: str = REGION) -> bool:
        """
        Create CertSentinel-Domains table with TTL.
        Run once during deployment.
        """
        client = boto3.client("dynamodb", region_name=region)
        try:
            client.create_table(
                TableName=TABLE_NAME,
                AttributeDefinitions=[
                    {"AttributeName": "domain",    "AttributeType": "S"},
                    {"AttributeName": "timestamp", "AttributeType": "S"},
                ],
                KeySchema=[
                    {"AttributeName": "domain",    "KeyType": "HASH"},
                    {"AttributeName": "timestamp", "KeyType": "RANGE"},
                ],
                BillingMode="PAY_PER_REQUEST",
            )
            # Enable TTL
            client.update_time_to_live(
                TableName=TABLE_NAME,
                TimeToLiveSpecification={
                    "Enabled":       True,
                    "AttributeName": "ttl",
                },
            )
            log.info(f"Table created: {TABLE_NAME}")
            return True

        except client.exceptions.ResourceInUseException:
            log.info(f"Table already exists: {TABLE_NAME}")
            return True
        except ClientError as e:
            log.error(f"Table creation failed: {e}")
            return False


# ---------------------------------------------------------------------------
# Smoke test (local mock — no real AWS needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Mock record
    mock_record = {
        "domain":        "paypa1-secure-login.xyz",
        "timestamp":     "2026-06-15T10:00:00+00:00",
        "infra_score":   0.91,
        "lexical_score": 0.87,
        "risk_score":    0.89,
        "campaign_id":   "abc123",
        "cluster_id":    3,
        "status":        "scored",
        "top_shap": {
            "tld_risk_score": 0.42,
            "edit_distance":  0.38,
            "entropy":        0.21,
        },
        "features": {
            "entropy":               3.9,
            "edit_distance":         1.0,
            "tld_risk_score":        0.9,
            "brand_keyword_present": 1,
            "subdomain_depth":       0,
            "domain_length":         23,
            "char_substitution_count": 2,
        }
    }

    print("DynamoDB record that would be written:")
    print(json.dumps({
        k: v for k, v in mock_record.items()
        if k != "features"
    }, indent=2))

    print("\nFeature summary that would be stored:")
    summary_keys = [
        "entropy", "edit_distance", "tld_risk_score",
        "brand_keyword_present", "subdomain_depth",
        "domain_length", "char_substitution_count"
    ]
    print(json.dumps({
        k: mock_record["features"].get(k)
        for k in summary_keys
    }, indent=2))

    print("\nTTL = 30 days from now:")
    from datetime import datetime, timedelta, timezone
    ttl = datetime.now(tz=timezone.utc) + timedelta(days=30)
    print(f"  {ttl.isoformat()}")
    print(f"  epoch: {int(ttl.timestamp())}")

    print("\nNote: Real DynamoDB write requires AWS credentials.")
    print("Run after: aws kinesis + DynamoDB activated.")