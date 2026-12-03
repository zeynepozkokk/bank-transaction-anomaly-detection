"""Central configuration for the bank transaction anomaly detection pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
POWERBI_DIR = ROOT / "powerbi"
IMAGES_DIR = ROOT / "docs" / "images"

SEED = 42

# Synthetic data size
N_CUSTOMERS = 1500
START_DATE = "2024-10-01"     # Oct-Dec 2024 = warm-up history (behavioural baselines), not reported
REPORT_START = "2025-01-01"   # scoring results, metrics and dashboard cover calendar year 2025
END_DATE = "2025-12-31"

# Share of customers that receive one injected fraud / AML scenario
ANOMALY_CUSTOMER_SHARE = 0.05

# Regulatory-style reporting threshold used by the structuring scenario (TRY)
REPORTING_THRESHOLD_TRY = 50_000

# Model
ISOLATION_FOREST_TREES = 300
# Weights chosen with a small grid search (see README, "Model results"): ML ranks,
# rules explain and add a nudge for known typologies.
ML_WEIGHT = 0.8          # weight of the ML score in the hybrid risk score
RULE_WEIGHT = 0.2        # weight of the rule engine score
ALERT_TOP_SHARE = 0.01   # share of transactions sent to the analyst alert queue

RISK_BANDS = [  # (lower bound inclusive, label)
    (75, "Critical"),
    (55, "High"),
    (40, "Medium"),
    (0, "Low"),
]

FEATURES = [
    "log_amount",
    "amount_ratio_to_median",
    "amount_zscore_customer",
    "is_night",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_24h_log",
    "log_secs_since_prev",
    "is_new_device",
    "is_new_beneficiary",
    "is_foreign",
    "is_away_from_home",
    "near_threshold",
    "near_threshold_48h",
    "is_transfer",
    "is_online_card",
]
