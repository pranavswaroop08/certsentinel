import os
import sys
import argparse
from datetime import datetime, timezone
import pandas as pd

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Add parent directory of certsentinel to search path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

try:
    from certsentinel.features.feature_builder import build_features, FeatureVector
    from certsentinel.parsing.x509_parser import ParsedCert
    FEATURES_AVAILABLE = True
except ImportError as e:
    print(f"❌ Error: Could not import certsentinel features modules: {e}")
    FEATURES_AVAILABLE = False


def extract_website_features(url: str, simulate: bool) -> dict:
    """
    Cleans URL, decomposes it, and extracts the 32 features using 
    the production-ready feature_builder.
    """
    from urllib.parse import urlparse
    try:
        parsed = urlparse(url)
        if not parsed.scheme:
            parsed = urlparse("http://" + url)
        domain = parsed.netloc if parsed.netloc else url
        if ":" in domain:
            domain = domain.split(":")[0]
        domain = domain.lower().strip()
    except Exception:
        domain = url.lower().strip()

    parsed_cert = None
    enrichment = {}
    graph_features = {}

    if simulate:
        # Simulate typical phishing certificate features
        parsed_cert = ParsedCert(
            domain=domain,
            all_domains=[domain],
            issuer_cn="Let's Encrypt Authority X3",
            validity_days=90,
            san_count=3,
            wildcard=False,
            not_before=datetime.now(timezone.utc)
        )
        
        # Simulate typical phishing enrichment network reputation
        enrichment = {
            "domain_age_hours": 0.5,
            "asn_rep_score": 0.8,
            "historical_ip_count": 1,
            "ip_diversity": 2,
            "first_seen_days_ago": 0.1,
            "registrant_country": "CN",
            "registrar": "namecheap"
        }
        
        # Simulate typical phishing campaign graph features
        graph_features = {
            "ns_degree": 15,
            "shared_ip_count": 8,
            "cert_reuse_partner_count": 3,
            "graph_component_size": 12,
            "asn_domain_count": 98
        }

    # Call the production feature_builder
    fv = build_features(
        domain=domain,
        parsed_cert=parsed_cert,
        enrichment=enrichment,
        graph_features=graph_features
    )
    
    # Convert FeatureVector to dictionary
    data = fv.to_dict()
    data["url"] = url
    data["domain_name"] = domain
    return data


def main():
    if not FEATURES_AVAILABLE:
        sys.exit(1)

    default_input = os.path.join(REPO_ROOT, "certsentinel", "data", "raw", "websites.csv")
    default_output = os.path.join(REPO_ROOT, "certsentinel", "data", "raw", "websites_features.csv")

    parser = argparse.ArgumentParser(description="Extract 32 production features for websites list.")
    parser.add_argument("--input", default=default_input, help="Path to input websites CSV/txt list.")
    parser.add_argument("--output", default=default_output, help="Path to output features CSV.")
    parser.add_argument("--simulate", type=str, default="true", help="Whether to simulate cert/network features (true/false).")
    args = parser.parse_args()

    simulate_bool = args.simulate.lower() == "true"

    print(f"🚀 Loading websites from: {args.input}")
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found at {args.input}")
        sys.exit(1)

    # Read URLs from file
    urls = []
    with open(args.input, "r", encoding="utf-8") as f:
        # Check if CSV style
        first_line = f.readline()
        f.seek(0)
        has_comma = "," in first_line
        
        if has_comma:
            try:
                df = pd.read_csv(args.input, header=None)
                url_col = 0
                for col in df.columns:
                    if df[col].astype(str).str.contains("://|www\\.").any():
                        url_col = col
                        break
                urls = df[url_col].dropna().astype(str).tolist()
            except Exception as e:
                print(f"⚠️ Warning parsing with pandas: {e}. Falling back to line-by-line reading.")

        if not urls:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    if "," in line:
                        parts = line.split(",")
                        found_url = False
                        for p in parts:
                            p = p.strip()
                            if "://" in p or "." in p:
                                urls.append(p)
                                found_url = True
                                break
                        if not found_url:
                            urls.append(parts[-1].strip())
                    else:
                        urls.append(line)

    # Deduplicate preserving order
    seen = set()
    urls = [x for x in urls if not (x in seen or seen.add(x))]
    
    print(f"📋 Loaded {len(urls)} unique URLs for feature extraction.")

    # Process
    features_list = []
    print(f"⚙️ Extracting 32 production features (simulate={simulate_bool})...")
    for idx, url in enumerate(urls):
        if (idx + 1) % 50 == 0 or idx == 0 or idx == len(urls) - 1:
            print(f"  - Processing website {idx + 1}/{len(urls)}: {url[:50]}...")
        try:
            feat_dict = extract_website_features(url, simulate_bool)
            features_list.append(feat_dict)
        except Exception as e:
            print(f"❌ Error processing {url}: {e}")

    if not features_list:
        print("❌ Error: No features were successfully extracted.")
        sys.exit(1)

    df_features = pd.DataFrame(features_list)
    
    # Reorder columns to put metadata first
    cols = list(df_features.columns)
    meta_cols = ["url", "domain_name"]
    for mc in meta_cols:
        if mc in cols:
            cols.remove(mc)
            cols.insert(0, mc)
    df_features = df_features[cols]

    # Save to output CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df_features.to_csv(args.output, index=False)
    print(f"✅ Successfully extracted features and saved to {args.output}")
    print(f"📊 Feature matrix shape: {df_features.shape}")


if __name__ == "__main__":
    main()
