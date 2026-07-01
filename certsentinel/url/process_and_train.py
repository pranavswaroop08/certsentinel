import os
import sys
import pandas as pd

# Ensure UTF-8 output encoding to prevent UnicodeEncodeError in Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

# Import our helper functions
from certsentinel.url.add_phishing import add_domains as add_phishing_domains
from certsentinel.url.add_benign import add_domains as add_benign_domains
from certsentinel.models.train_custom import main as train_model

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python process_and_train.py <path_to_labeled_csv>")
        sys.exit(1)

    input_csv = sys.argv[1]
    if not os.path.exists(input_csv):
        print(f"❌ Error: Input file not found at {input_csv}")
        sys.exit(1)

    print(f"🚀 Loading dataset from {input_csv}...")
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        sys.exit(1)

    # Standardize column names
    df = df.rename(columns={"Domain": "domain", "Domain ": "domain"})
    
    if "domain" not in df.columns or "label" not in df.columns:
        print("❌ Error: CSV must contain 'Domain' (or 'domain') and 'label' columns.")
        sys.exit(1)

    # Separate classes
    phish_df = df[df["label"] == 1]
    benign_df = df[df["label"] == 0]

    num_phish = len(phish_df)
    num_benign = len(benign_df)

    print(f"📊 Found: {num_phish:,} phishing and {num_benign:,} benign domains.")

    if num_phish == 0 or num_benign == 0:
        print("❌ Error: Both classes must have at least 1 domain to balance.")
        sys.exit(1)

    # Balance the dataset (match the counts)
    min_count = min(num_phish, num_benign)
    print(f"⚖️ Balancing classes to match size of {min_count:,} each...")

    phish_balanced = phish_df.sample(n=min_count, random_state=42)["domain"].tolist()
    benign_balanced = benign_df.sample(n=min_count, random_state=42)["domain"].tolist()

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
