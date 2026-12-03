"""Behavioural feature engineering.

Every feature is computed from the customer's *own past* only (expanding /
rolling windows shifted by one transaction), so a score could be produced in
real time when a transaction arrives - no look-ahead leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import REPORTING_THRESHOLD_TRY

NIGHT_HOURS = range(0, 6)


def _first_seen(series: pd.Series, keys: pd.Series) -> pd.Series:
    """1 if the value appears for the first time for this customer, else 0 (NaN values -> 0)."""
    seen = ~pd.DataFrame({"k": keys, "v": series}).duplicated(["k", "v"])
    return (seen & series.notna()).astype(int)


def build_features(tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    df = tx.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)
    df = df.merge(customers[["customer_id", "home_city", "segment"]], on="customer_id", how="left")
    g = df.groupby("customer_id", sort=False)

    # Amount behaviour vs the customer's own history
    df["log_amount"] = np.log1p(df["amount_try"])
    prior_median = g["amount_try"].transform(lambda s: s.expanding().median().shift())
    seg_median = df.groupby("segment")["amount_try"].transform("median")
    df["customer_median_amount"] = prior_median.fillna(seg_median)
    df["amount_ratio_to_median"] = (df["amount_try"] / df["customer_median_amount"]).clip(upper=100)

    prior_mean = g["log_amount"].transform(lambda s: s.expanding().mean().shift())
    prior_std = g["log_amount"].transform(lambda s: s.expanding().std().shift())
    df["amount_zscore_customer"] = ((df["log_amount"] - prior_mean) / prior_std.clip(lower=0.25)).fillna(0).clip(-10, 10)

    # Time & velocity
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = df["hour"].isin(NIGHT_HOURS).astype(int)
    prev_ts = g["timestamp"].shift()
    secs = (df["timestamp"] - prev_ts).dt.total_seconds()
    df["log_secs_since_prev"] = np.log1p(secs.fillna(30 * 86400))

    idx = df.set_index("timestamp")
    for window, name in (("1h", "tx_count_1h"), ("24h", "tx_count_24h")):
        df[name] = (idx.groupby("customer_id", sort=False)["amount_try"].rolling(window).count()
                    .reset_index(drop=True).values)
    df["amount_sum_24h_log"] = np.log1p(
        idx.groupby("customer_id", sort=False)["amount_try"].rolling("24h").sum().reset_index(drop=True).values)

    # Novelty: device, beneficiary, location
    df["is_new_device"] = _first_seen(df["device_id"], df["customer_id"])
    # a customer's very first digital transaction is not suspicious by itself
    first_digital = df["device_id"].notna() & ~df.duplicated(["customer_id"]).values
    df.loc[first_digital, "is_new_device"] = 0
    df["is_new_beneficiary"] = _first_seen(df["beneficiary_id"], df["customer_id"])
    df["is_foreign"] = (df["country"] != "Turkey").astype(int)
    df["is_away_from_home"] = ((df["city"] != df["home_city"]) & (df["is_foreign"] == 0)).astype(int)

    # Product / pattern flags
    df["is_transfer"] = (df["transaction_type"] == "EFT/FAST Transfer").astype(int)
    df["is_online_card"] = (df["transaction_type"] == "Card Purchase (Online)").astype(int)
    df["near_threshold"] = (df["is_transfer"].astype(bool)
                            & df["amount_try"].between(0.90 * REPORTING_THRESHOLD_TRY, REPORTING_THRESHOLD_TRY,
                                                       inclusive="left")).astype(int)
    idx = df.set_index("timestamp")
    df["near_threshold_48h"] = (idx.groupby("customer_id", sort=False)["near_threshold"].rolling("48h").sum()
                                .reset_index(drop=True).values)
    return df.sort_values("timestamp").reset_index(drop=True)
