import os
import sys
import pandas as pd
from urllib.parse import urlparse

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_CSV = os.path.join(BASE_DIR, "phishing.csv")

# Standard 17-column format of phishing.csv / benign.csv
COLUMNS = [
    "Domain", "Having_@_symbol", "Having_IP", "Path", "Prefix_suffix_separation",
    "Protocol", "Redirection_//_symbol", "Sub_domains", "URL_Length", "age_domain",
    "dns_record", "domain_registration_length", "http_tokens", "label",
    "statistical_report", "tiny_url", "web_traffic"
]

def clean_and_extract_domain(url_or_domain: str) -> tuple[str, str, str]:
    """Extract domain, path, and protocol from a URL/domain string."""
    url_or_domain = url_or_domain.strip()
    if not url_or_domain:
        return "", "", ""
        
    # Standardize input to have a protocol for urlparse if it looks like a URL
    parsed = urlparse(url_or_domain)
    if not parsed.scheme:
        # If no scheme, try parsing with http:// prefix
        parsed = urlparse("http://" + url_or_domain)
        
    domain = parsed.hostname or parsed.path
    if not domain:
        domain = url_or_domain
        
    # Strip port if any
    if ":" in domain:
        domain = domain.split(":")[0]
        
    return domain.lower().strip(), parsed.path, parsed.scheme

def add_domains(inputs: list[str]):
    new_rows = []
    
    for inp in inputs:
        domain, path, protocol = clean_and_extract_domain(inp)
        if not domain:
            continue
            
        # Create a new row matching the 17-column format (phishing = 1)
        row = {col: 0 for col in COLUMNS}
        row["Domain"] = domain
        row["Path"] = path if path else "/"
        row["Protocol"] = protocol if protocol else "http"
        row["label"] = 1  # Phishing
        
        # Basic heuristic values
        row["URL_Length"] = len(inp)
        row["Having_@_symbol"] = 1 if "@" in inp else 0
        row["Redirection_//_symbol"] = 1 if "//" in path else 0
        row["Sub_domains"] = max(0, domain.count(".") - 1)
        
        new_rows.append(row)
        
    if not new_rows:
        print("⚠️ No valid domains/URLs to add.")
        return
        
    new_df = pd.DataFrame(new_rows)
    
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
        # Treat args as list of domains/URLs
        add_domains(sys.argv[1:])

if __name__ == "__main__":
    main()
