import os
import sys
import pandas as pd
from urllib.parse import urlparse

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

from features.feature_builder import build_features
from parsing.x509_parser import parse_domain_string
from features.enrichment import get_enrichment_provider

TARGET_CSV = os.path.join(BASE_DIR, "phishing.csv")

def clean_and_extract_domain(url_or_domain: str) -> str:
    """Extract domain from a URL/domain string."""
    url_or_domain = url_or_domain.strip()
    if not url_or_domain:
        return ""
        
    parsed = urlparse(url_or_domain)
    if not parsed.scheme:
        parsed = urlparse("http://" + url_or_domain)
        
    domain = parsed.hostname or parsed.path
    if not domain:
        domain = url_or_domain
        
    if ":" in domain:
        domain = domain.split(":")[0]
        
    return domain.lower().strip()

def process_single(inp: str, provider) -> dict:
    domain = clean_and_extract_domain(inp)
    if not domain:
        return None
        
    parsed = parse_domain_string(domain)
    if parsed is None:
        return None
        
    # Get live network/WHOIS enrichment
    enrichment_data = {}
    try:
        enrich = provider.enrich_domain(domain)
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

    # Build the 31-feature vector
    fv = build_features(domain=domain, parsed_cert=parsed, enrichment=enrichment_data)
    
    row_dict = fv.to_dict()
    row_dict["label"] = 1  # Phishing
    row_dict["domain"] = domain
    return row_dict

def add_domains(inputs: list[str]):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    provider = get_enrichment_provider()
    new_rows = []
    
    print(f"⚙️ Running features extraction in parallel for {len(inputs)} domains...")
    with ThreadPoolExecutor(max_workers=60) as executor:
        futures = {executor.submit(process_single, inp, provider): inp for inp in inputs}
        completed = 0
        total = len(futures)
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                new_rows.append(res)
            completed += 1
            if completed % 100 == 0 or completed == total:
                print(f"   Progress: {completed}/{total} domains processed ({completed/total*100:.1f}%)")
        
    if not new_rows:
        print("⚠️ No valid domains/URLs to add.")
        return
        
    new_df = pd.DataFrame(new_rows)
    
    # Ensure correct column ordering: domain, label first, then the 31 features
    cols = ["domain", "label"] + [c for c in new_df.columns if c not in ["domain", "label"]]
    new_df = new_df[cols]
    
    # Convert 'asn' to numeric to prevent object dtype issues
    if "asn" in new_df.columns:
        new_df["asn"] = pd.to_numeric(new_df["asn"], errors="coerce").fillna(-1.0)
        
    # Append to existing CSV or create new if it doesn't exist
    if os.path.exists(TARGET_CSV):
        # Ensure the file ends with a newline before appending
        with open(TARGET_CSV, "r+b") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                last_char = f.read(1)
                if last_char != b"\n" and last_char != b"\r":
                    f.write(b"\n")
                    
        new_df.to_csv(TARGET_CSV, mode="a", header=False, index=False)
        total_urls = len(pd.read_csv(TARGET_CSV))
        print(f"✅ Successfully added {len(new_rows)} new phishing domains to {TARGET_CSV}")
        print(f"📈 Total phishing domains available for training: {total_urls}")
    else:
        new_df.to_csv(TARGET_CSV, index=False)
        print(f"✅ Created {TARGET_CSV} with {len(new_rows)} phishing domains.")
        print(f"📈 Total phishing domains available for training: {len(new_rows)}")

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python add_phishing.py <domain_or_url>")
        print("  python add_phishing.py --file <path_to_txt_file>")
        sys.exit(1)
        
    if sys.argv[1] == "--file":
        if len(sys.argv) < 3:
            print("❌ Error: Please specify the path to the text file.")
            sys.exit(1)
        file_path = sys.argv[2]
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found at {file_path}")
            sys.exit(1)
            
        with open(file_path, "r", encoding="utf-8") as f:
            inputs = [line.strip() for line in f if line.strip()]
        add_domains(inputs)
    else:
        add_domains(sys.argv[1:])

if __name__ == "__main__":
    main()
