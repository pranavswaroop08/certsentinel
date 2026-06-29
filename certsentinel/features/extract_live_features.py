import os
import sys
import argparse
import pandas as pd
from datetime import datetime, timezone

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Add parent directory of certsentinel to search path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

try:
    from features.feature_builder import build_features, FeatureVector
    FEATURES_AVAILABLE = True
except ImportError as e:
    print(f"❌ Error: Could not import feature_builder: {e}")
    FEATURES_AVAILABLE = False


class MockCert:
    """Mock certificate object matching ParsedCert/ParsedCertificate structure expected by build_features."""
    def __init__(self, row):
        self.issuer_cn = str(row.get("cert_issuer", ""))
        self.validity_days = int(row.get("validity_days", 90))
        self.san_count = int(row.get("san_count", 1))
        # Support wildcard attributes
        self.wildcard = str(row.get("wildcard_present", "False")).lower() == "true"
        self.wildcard_present = self.wildcard
        
        # Parse not_before from string format "YYYY-MM-DD HH:MM:SS"
        nb_str = row.get("not_before", "")
        if pd.notna(nb_str) and nb_str:
            try:
                self.not_before = datetime.strptime(str(nb_str), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except Exception:
                self.not_before = None
        else:
            self.not_before = None


def extract_features_for_row(row: dict) -> dict:
    domain = str(row.get("domain", "")).strip()
    mock_cert = MockCert(row)
    
    # We build features with the domain and its associated crawled cert metadata
    fv = build_features(
        domain=domain,
        parsed_cert=mock_cert,
        enrichment={},
        graph_features={}
    )
    
    feat_dict = fv.to_dict()
    feat_dict["domain"] = domain
    return feat_dict


def main():
    if not FEATURES_AVAILABLE:
        sys.exit(1)

    default_input = os.path.join(PROJECT_ROOT, "data", "raw", "ct_live_domains.csv")
    default_output = os.path.join(PROJECT_ROOT, "data", "raw", "ct_live_features.csv")

    parser = argparse.ArgumentParser(description="Extract 32-feature matrix from ct_live_domains.csv.")
    parser.add_argument("--input", default=default_input, help="Path to input ct_live_domains CSV.")
    parser.add_argument("--output", default=default_output, help="Path to output features CSV.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of rows to process (0 = all).")
    args = parser.parse_args()

    print(f"🚀 Loading live domains from: {args.input}")
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found at {args.input}")
        sys.exit(1)

    try:
        # Load domains CSV
        df = pd.read_csv(args.input)
    except Exception as e:
        print(f"❌ Error reading input CSV: {e}")
        sys.exit(1)

    # Apply limit if specified
    if args.limit > 0:
        df = df.head(args.limit)

    print(f"📋 Loaded {len(df):,} domains for feature extraction.")

    # Process and build feature vectors
    features_list = []
    print("⚙️ Building features matrix...")
    
    for idx, (_, row) in enumerate(df.iterrows()):
        if (idx + 1) % 10000 == 0 or idx == 0 or idx == len(df) - 1:
            print(f"  - Processed {idx + 1}/{len(df)} domains...")
            
        try:
            feat_dict = extract_features_for_row(dict(row))
            features_list.append(feat_dict)
        except Exception as e:
            print(f"❌ Error processing domain '{row.get('domain')}': {e}")

    if not features_list:
        print("❌ Error: No features were successfully extracted.")
        sys.exit(1)

    # Save to output CSV
    df_features = pd.DataFrame(features_list)
    
    # Ensure domain column is first
    cols = list(df_features.columns)
    if "domain" in cols:
        cols.remove("domain")
        cols.insert(0, "domain")
    df_features = df_features[cols]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df_features.to_csv(args.output, index=False)
    
    print(f"✅ Successfully built features matrix and saved to {args.output}")
    print(f"📊 Feature matrix shape: {df_features.shape}")


if __name__ == "__main__":
    main()
