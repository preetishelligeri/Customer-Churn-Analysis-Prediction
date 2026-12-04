from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "Telco_Customer_Churn.csv"
CLEAN = ROOT / "data" / "telco_clean.csv"
ENCODED = ROOT / "data" / "telco_encoded.csv"
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "outputs"
FIG.mkdir(parents=True, exist_ok=True)
