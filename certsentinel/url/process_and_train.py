import os
import sys
import pandas as pd

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

# Import our helper functions
from certsentinel.url.add_phishing import add_domains as add_phishing_domains
from certsentinel.url.add_benign import add_domains as add_benign_domains
from certsentinel.models.train_custom import main as train_model

def load_domains(file_path: str) -> list[str]:
    """Helper to load domain/URL list from either a .csv or .txt file."""
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found at {file_path}")
        sys.exit(1)
        
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".csv":
        try:
            # Read first 100 rows to detect the correct domain column safely
            df_sample = pd.read_csv(file_path, nrows=100, header=None)
            
            # Helper to check if a value looks like a domain or URL
            def is_domain_like(val):
                val_str = str(val).strip().lower()
                if not val_str or val_str.isdigit() or len(val_str) < 4:
                    return False
                return "." in val_str and not val_str.endswith(".") and any(c.isalpha() for c in val_str)
                
            best_col = None
            max_domains = -1
            
            for col in df_sample.columns:
                domain_count = sum(df_sample[col].dropna().apply(is_domain_like))
                if domain_count > max_domains:
                    max_domains = domain_count
                    best_col = col
                    
            if best_col is not None and max_domains > 0:
                # Read the full file now that we know the correct column index
                df = pd.read_csv(file_path, header=None)
                
                # Check if first row is a header
                first_val = str(df.loc[0, best_col]).lower().strip()
                header_words = ["url", "domain", "domain_name", "domain name", "hostname", "phish_detail_url"]
                start_idx = 1 if first_val in header_words else 0
                
                return df.loc[start_idx:, best_col].dropna().astype(str).tolist()
            else:
                # Fallback to standard reading
                df = pd.read_csv(file_path)
                return df.iloc[:, 0].dropna().astype(str).tolist()
        except Exception as e:
            print(f"❌ Error reading CSV {file_path}: {e}")
            sys.exit(1)
    else:
        # Treat as plain text file (one URL/domain per line)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"❌ Error reading text file {file_path}: {e}")
            sys.exit(1)

def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python process_and_train.py <phishing_file> <benign_file>")
        print("\nNote: Files can be .csv (with domain column) or .txt (one URL per line).")
        sys.exit(1)

    phish_file = sys.argv[1]
    benign_file = sys.argv[2]

    print(f"🚀 Loading datasets...")
    phish_domains = load_domains(phish_file)
    benign_domains = load_domains(benign_file)

    num_phish = len(phish_domains)
    num_benign = len(benign_domains)

    print(f"📊 Found: {num_phish:,} phishing domains and {num_benign:,} benign domains.")

    if num_phish == 0 or num_benign == 0:
        print("❌ Error: Both files must have at least 1 domain to balance.")
        sys.exit(1)

    # Balance the datasets
    min_count = min(num_phish, num_benign)
    print(f"⚖️ Balancing classes to match size of {min_count:,} each...")

    # Randomly sample to balance
    import random
    random.seed(42)
    phish_balanced = random.sample(phish_domains, min_count)
    benign_balanced = random.sample(benign_domains, min_count)

    # Feed to add_phishing.py
    print(f"\n📥 Feeding {min_count} phishing domains to add_phishing pipeline...")
    add_phishing_domains(phish_balanced)

    # Feed to add_benign.py
    print(f"\n📥 Feeding {min_count} benign domains to add_benign pipeline...")
    add_benign_domains(benign_balanced)

    # Trigger training
    print("\n🏋️ Starting XGBoost training on the updated balanced dataset...")
    train_model()

if __name__ == "__main__":
    main()
