"""Sanity tests: no look-ahead leakage, rule logic, and alert/band consistency."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detect import RULES, rule_hits  # noqa: E402
from features import build_features  # noqa: E402

CUSTOMERS = pd.DataFrame({"customer_id": ["C1"], "home_city": ["Istanbul"], "segment": ["Retail"]})


def _tx(rows):
    cols = ["transaction_id", "timestamp", "customer_id", "channel", "transaction_type", "merchant_category",
            "amount_try", "city", "country", "device_id", "beneficiary_id"]
    return pd.DataFrame(rows, columns=cols)


def test_first_seen_device_and_beneficiary():
    tx = _tx([
        ("T1", "2025-01-01 10:00", "C1", "Mobile", "EFT/FAST Transfer", None, 500, "Istanbul", "Turkey", "D1", "B1"),
        ("T2", "2025-01-02 10:00", "C1", "Mobile", "EFT/FAST Transfer", None, 500, "Istanbul", "Turkey", "D1", "B1"),
        ("T3", "2025-01-03 10:00", "C1", "Mobile", "EFT/FAST Transfer", None, 500, "Istanbul", "Turkey", "D2", "B2"),
    ])
    f = build_features(tx, CUSTOMERS).set_index("transaction_id")
    assert f.loc["T1", "is_new_device"] == 0          # first digital tx is not suspicious
    assert f.loc["T2", "is_new_device"] == 0
    assert f.loc["T3", "is_new_device"] == 1
    assert f.loc["T3", "is_new_beneficiary"] == 1


def test_no_lookahead_in_median():
    """A huge future transaction must not change the baseline of earlier ones."""
    base = [("T1", "2025-01-01 10:00", "C1", "POS", "Card Purchase (In-store)", "Grocery", 100, "Istanbul", "Turkey", None, None),
            ("T2", "2025-01-02 10:00", "C1", "POS", "Card Purchase (In-store)", "Grocery", 100, "Istanbul", "Turkey", None, None)]
    future = [("T3", "2025-01-03 10:00", "C1", "POS", "Card Purchase (In-store)", "Grocery", 1_000_000, "Istanbul", "Turkey", None, None)]
    a = build_features(_tx(base), CUSTOMERS).set_index("transaction_id")
    b = build_features(_tx(base + future), CUSTOMERS).set_index("transaction_id")
    assert a.loc["T2", "amount_ratio_to_median"] == pytest.approx(b.loc["T2", "amount_ratio_to_median"])
    assert b.loc["T3", "amount_ratio_to_median"] == 100  # clipped


def test_velocity_window():
    rows = [(f"T{i}", f"2025-01-01 10:{10 * i:02d}", "C1", "Internet", "Card Purchase (Online)", "Entertainment",
             20, "-", "Cyprus", "D9", None) for i in range(4)]
    f = build_features(_tx(rows), CUSTOMERS)
    assert f["tx_count_1h"].tolist() == [1, 2, 3, 4]


def test_rules_fire_for_structuring_and_card_testing():
    row = pd.Series(dict(amount_ratio_to_median=1, is_new_device=0, is_transfer=1, is_new_beneficiary=0,
                         amount_try=48_000, is_night=0, tx_count_1h=1, is_foreign=0, is_online_card=0,
                         near_threshold=1, near_threshold_48h=3))
    codes = {RULES[i][0] for i in rule_hits(row)}
    assert {"R08_NEAR_THRESHOLD", "R09_STRUCTURING"} <= codes

    row = row.copy()
    row.update(dict(is_transfer=0, near_threshold=0, near_threshold_48h=0, amount_try=20,
                    tx_count_1h=5, is_foreign=1, is_online_card=1))
    codes = {RULES[i][0] for i in rule_hits(row)}
    assert codes == {"R06_VELOCITY", "R07_FOREIGN_ONLINE"}


def test_alert_queue_matches_high_and_critical_bands():
    p = Path(__file__).resolve().parents[1] / "powerbi" / "data" / "fact_transactions.csv"
    if not p.exists():
        pytest.skip("run src/pipeline.py first")
    f = pd.read_csv(p, usecols=["is_alert", "risk_band"])
    assert (f["is_alert"] == f["risk_band"].isin(["High", "Critical"]).astype(int)).all()
