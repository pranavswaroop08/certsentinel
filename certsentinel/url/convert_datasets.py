import os
import sys
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from features.feature_builder import build_features
from parsing.x509_parser import parse_domain_string
from features.enrichment import get_enrichment_provider

PHISHING_CSV = os.path.join(PROJECT_ROOT, "url", "phishing.csv")
BENIGN_CSV = os.path.join(PROJECT_ROOT, "url", "benign.csv")

def process_single_domain(domain_name: str, label: int, provider):
    domain_name = domain_name.strip()
    parsed = parse_domain_string(domain_name)
    if parsed is None:
        return None
        
    enrichment_data = {}
    try:
        enrich = provider.enrich_domain(domain_name)
        creation_date = enrich.get("creation_date")
        if creation_date:
            from datetime import datetime, timezone
            age_delta = datetime.now(timezone.utc) - creation_date
            enrichment_data["domain_age_hours"] = age_delta.total_seconds() / 3600.0
            
        enrichment_data["asn"] = enrich.get("asn")
        enrichment_data["registrar"] = enrich.get("registrar", "")
        enrichment_data["registrant_country"] = enrich.get("country", "")
        enrichment_data["nameservers"] = enrich.get("nameservers", [])
        enrichment_data["ip_diversity"] = len(enrich.get("ips", []))
        enrichment_data["current_ip_count"] = len(enrich.get("ips", []))
    except Exception:
        pass

    fv = build_features(domain=domain_name, parsed_cert=parsed, enrichment=enrichment_data)
    row_dict = fv.to_dict()
    row_dict["label"] = label
    row_dict["domain"] = domain_name
    return row_dict

def convert_file(csv_path, label):
    if not os.path.exists(csv_path):
        print(f"⚠️ File not found: {csv_path}")
        return
        
    print(f"📖 Reading {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"Domain": "domain", "Domain ": "domain"})
    
    if "domain" not in df.columns:
        print(f"❌ Error: 'Domain' column not found in {csv_path}")
        return

    domains = df["domain"].dropna().tolist()
    print(f"⚙️ Running {len(domains)} domains through feature builder in parallel...")
    
    provider = get_enrichment_provider()
    results = []
    
    with ThreadPoolExecutor(max_workers=60) as executor:
        futures = {
            executor.submit(process_single_domain, str(d), label, provider): d
            for d in domains
        }
        
        completed = 0
        total = len(futures)
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                results.append(res)
            completed += 1
            if completed % 100 == 0 or completed == total:
                print(f"   Progress: {completed}/{total} domains converted ({completed/total*100:.1f}%)")
                
    new_df = pd.DataFrame(results)
    
    # Reorder columns to have domain, label first, then the 31 features
    cols = ["domain", "label"] + [c for c in new_df.columns if c not in ["domain", "label"]]
    new_df = new_df[cols]
    
    new_df.to_csv(csv_path, index=False)
    print(f"✅ Successfully converted and saved: {csv_path} (Total rows: {len(new_df)})")

def main():
    print("🚀 Starting conversion of datasets to 31-feature format...")
    convert_file(PHISHING_CSV, 1)
    convert_file(BENIGN_CSV, 0)
    print("🎉 All datasets converted successfully!")

if __name__ == "__main__":
    main()
