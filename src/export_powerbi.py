"""Export a Power BI-ready star schema from the scored transactions."""
from __future__ import annotations

import json

import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, POWERBI_DIR
from detect import RULES

OUT = POWERBI_DIR / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PROCESSED / "scored_transactions.csv", parse_dates=["timestamp"])
    customers = pd.read_csv(DATA_RAW / "customers.csv")
    metrics = json.loads((DATA_PROCESSED / "model_metrics.json").read_text())

    df["date_key"] = df["timestamp"].dt.strftime("%Y%m%d").astype(int)
    fact_cols = ["transaction_id", "date_key", "timestamp", "hour", "customer_id", "channel", "transaction_type",
                 "merchant_category", "amount_try", "city", "country", "is_foreign", "is_new_device",
                 "is_new_beneficiary", "is_night", "tx_count_1h", "amount_ratio_to_median", "ml_score",
                 "rule_score", "risk_score", "risk_band", "is_alert", "alert_reason_en", "alert_reason_tr",
                 "scenario", "is_fraud_label"]
    df["amount_ratio_to_median"] = df["amount_ratio_to_median"].round(2)  # stable, readable output
    df[fact_cols].to_csv(OUT / "fact_transactions.csv", index=False)

    hits = (df.loc[df["rules_triggered"].notna() & (df["rules_triggered"] != ""), ["transaction_id", "rules_triggered"]]
            .assign(rule_code=lambda d: d["rules_triggered"].str.split(","))
            .explode("rule_code")[["transaction_id", "rule_code"]])
    hits.to_csv(OUT / "bridge_rule_hits.csv", index=False)

    catalogue = {
        "R01_AMOUNT_EXTREME": ("Amount >= 8x the customer's median", "Tutar müşteri medyanının 8 katı veya üstü", "Amount"),
        "R02_AMOUNT_HIGH": ("Amount 4-8x the customer's median", "Tutar müşteri medyanının 4-8 katı", "Amount"),
        "R03_NEW_DEVICE_TRANSFER": ("Transfer from a never-seen device", "Daha önce görülmemiş cihazdan transfer", "Account takeover"),
        "R04_NEW_BENEFICIARY": ("Transfer >= 5,000 TRY to a new beneficiary", "Yeni alıcıya 5.000 TL ve üzeri transfer", "Account takeover"),
        "R05_NIGHT_TRANSFER": ("Transfer between 00:00 and 05:59", "00:00-05:59 arası transfer", "Account takeover"),
        "R06_VELOCITY": ("3+ transactions within 1 hour", "1 saat içinde 3+ işlem", "Velocity"),
        "R07_FOREIGN_ONLINE": ("Online card payment abroad", "Yurt dışında online kart ödemesi", "Card fraud"),
        "R08_NEAR_THRESHOLD": ("Transfer at 90-100% of the 50,000 TRY threshold", "50.000 TL eşiğinin %90-100'ü arası transfer", "AML"),
        "R09_STRUCTURING": ("2+ near-threshold transfers within 48 hours", "48 saatte 2+ eşik-altı transfer", "AML"),
    }
    pd.DataFrame([{"rule_code": code, "points": pts, "description_en": catalogue[code][0],
                   "description_tr": catalogue[code][1], "typology": catalogue[code][2]}
                  for code, pts, _, _ in RULES]).to_csv(OUT / "dim_rule.csv", index=False)

    customers.to_csv(OUT / "dim_customer.csv", index=False)

    dates = pd.date_range(df["timestamp"].min().normalize(), df["timestamp"].max().normalize(), freq="D")
    pd.DataFrame({
        "date_key": dates.strftime("%Y%m%d").astype(int), "date": dates.date, "year": dates.year,
        "quarter": "Q" + dates.quarter.astype(str), "month_no": dates.month, "month": dates.strftime("%b"),
        "week_no": dates.isocalendar().week.values, "weekday": dates.strftime("%a"),
        "is_weekend": (dates.weekday >= 5).astype(int),
    }).to_csv(OUT / "dim_date.csv", index=False)

    pd.DataFrame({"risk_band": ["Critical", "High", "Medium", "Low"], "sort_order": [1, 2, 3, 4],
                  "color_hex": ["#B42318", "#E8590C", "#F2C94C", "#9AA5B1"]}).to_csv(OUT / "dim_risk_band.csv", index=False)

    flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    pd.DataFrame({"metric": list(flat), "value": list(flat.values())}).to_csv(OUT / "model_metrics.csv", index=False)
    pd.DataFrame({"scenario": list(metrics["recall_by_scenario"]),
                  "recall": list(metrics["recall_by_scenario"].values())}).to_csv(OUT / "scenario_recall.csv", index=False)
    print("Exported:", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
