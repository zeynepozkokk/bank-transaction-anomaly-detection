"""Hybrid anomaly detection: Isolation Forest (unsupervised AI) + explainable rule engine.

Why hybrid?  Banks rarely run a pure black-box model in production: analysts and
auditors need a reason for every alert. The ML model finds unusual combinations
nobody wrote a rule for; the rules give human-readable reason codes and encode
known typologies (account takeover, card testing, structuring).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from config import (
    ALERT_TOP_SHARE,
    DATA_PROCESSED,
    FEATURES,
    ISOLATION_FOREST_TREES,
    ML_WEIGHT,
    REPORT_START,
    RISK_BANDS,
    RULE_WEIGHT,
    SEED,
)

# (code, points, English text, Turkish text)
RULES = [
    ("R01_AMOUNT_EXTREME", 35, "Amount {ratio:.0f}x the customer's usual amount", "Tutar müşterinin olağan tutarının {ratio:.0f} katı"),
    ("R02_AMOUNT_HIGH", 15, "Amount {ratio:.0f}x the customer's usual amount", "Tutar müşterinin olağan tutarının {ratio:.0f} katı"),
    ("R03_NEW_DEVICE_TRANSFER", 20, "Transfer from a never-seen device", "Daha önce görülmemiş cihazdan transfer"),
    ("R04_NEW_BENEFICIARY", 15, "Large transfer to a new beneficiary", "Yeni alıcıya yüksek tutarlı transfer"),
    ("R05_NIGHT_TRANSFER", 15, "Transfer at night ({hour:02d}:00)", "Gece saatinde transfer ({hour:02d}:00)"),
    ("R06_VELOCITY", 25, "{n1h:.0f} transactions within 1 hour", "1 saat içinde {n1h:.0f} işlem"),
    ("R07_FOREIGN_ONLINE", 15, "Online card payment abroad ({country})", "Yurt dışında online kart ödemesi ({country})"),
    ("R08_NEAR_THRESHOLD", 20, "Transfer just under the 50,000 TRY reporting threshold", "50.000 TL bildirim eşiğinin hemen altında transfer"),
    ("R09_STRUCTURING", 25, "{nt:.0f} near-threshold transfers within 48 hours", "48 saatte {nt:.0f} eşik-altı transfer"),
]


def rule_hits(r: pd.Series) -> list[tuple[str, int]]:
    hits = []
    if r.amount_ratio_to_median >= 8:
        hits.append(0)
    elif r.amount_ratio_to_median >= 4:
        hits.append(1)
    if r.is_new_device and r.is_transfer:
        hits.append(2)
    if r.is_new_beneficiary and r.amount_try >= 5_000:
        hits.append(3)
    if r.is_night and r.is_transfer:
        hits.append(4)
    if r.tx_count_1h >= 3:
        hits.append(5)
    if r.is_foreign and r.is_online_card:
        hits.append(6)
    if r.near_threshold:
        hits.append(7)
    if r.near_threshold_48h >= 2:
        hits.append(8)
    return hits


def explain(r: pd.Series, hits: list[int], lang: int) -> str:
    """lang: 2 = English, 3 = Turkish. Top-3 reasons by points."""
    ctx = dict(ratio=r.amount_ratio_to_median, hour=int(r.hour), n1h=r.tx_count_1h,
               country=r.country, nt=r.near_threshold_48h)
    ranked = sorted(hits, key=lambda i: -RULES[i][1])[:3]
    return " | ".join(RULES[i][lang].format(**ctx) for i in ranked)


def band(score: float) -> str:
    for lower, label in RISK_BANDS:
        if score >= lower:
            return label
    return "Low"


def score(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X = df[FEATURES].astype(float).values
    model = IsolationForest(n_estimators=ISOLATION_FOREST_TREES, contamination="auto", random_state=SEED, n_jobs=-1)
    model.fit(X)
    raw = -model.score_samples(X)                      # higher = more anomalous
    # Warm-up months only build behavioural history; everything below covers the reporting period
    df = df.assign(_raw=raw).loc[lambda d: d["timestamp"] >= REPORT_START].reset_index(drop=True)
    raw = df.pop("_raw").values
    lo, hi = np.percentile(raw, 50), raw.max()
    df["ml_score"] = (100 * (raw - lo) / (hi - lo)).clip(0, 100).round(1)

    hits = df.apply(rule_hits, axis=1)
    df["rule_score"] = hits.apply(lambda h: min(100, sum(RULES[i][1] for i in h)))
    df["rules_triggered"] = hits.apply(lambda h: ",".join(RULES[i][0] for i in h))
    df["risk_score"] = (ML_WEIGHT * df["ml_score"] + RULE_WEIGHT * df["rule_score"]).round(1)

    # Alert queue = top ALERT_TOP_SHARE of transactions (analyst capacity). The "High" band starts
    # exactly at that cutoff so that alert queue == High + Critical.
    cutoff = df["risk_score"].quantile(1 - ALERT_TOP_SHARE)
    df["is_alert"] = (df["risk_score"] >= cutoff).astype(int)
    df["risk_band"] = df["risk_score"].apply(band)
    df.loc[(df["is_alert"] == 1) & df["risk_band"].isin(["Medium", "Low"]), "risk_band"] = "High"
    df.loc[(df["is_alert"] == 0) & df["risk_band"].isin(["High", "Critical"]), "risk_band"] = "Medium"
    reason_en, reason_tr = [], []
    for (_, r), h in zip(df.iterrows(), hits):
        if not r.is_alert:
            reason_en.append(""); reason_tr.append(""); continue
        en, tr = explain(r, h, 2), explain(r, h, 3)
        reason_en.append(en or "Unusual combination of behaviour detected by the ML model")
        reason_tr.append(tr or "ML modeli olağan dışı bir davranış kombinasyonu tespit etti")
    df["alert_reason_en"], df["alert_reason_tr"] = reason_en, reason_tr

    y = df["is_fraud_label"].values
    metrics = {"alert_cutoff_risk_score": round(float(cutoff), 1), "n_transactions": int(len(df)),
               "n_alerts": int(df.is_alert.sum()), "n_true_anomalies": int(y.sum())}
    for col, name in (("ml_score", "ml_only"), ("rule_score", "rules_only"), ("risk_score", "hybrid")):
        metrics[f"{name}_roc_auc"] = round(float(roc_auc_score(y, df[col])), 3)
        metrics[f"{name}_pr_auc"] = round(float(average_precision_score(y, df[col])), 3)
    tp = int(((df.is_alert == 1) & (y == 1)).sum())
    metrics["alert_precision"] = round(tp / metrics["n_alerts"], 3)
    metrics["alert_recall"] = round(tp / metrics["n_true_anomalies"], 3)
    metrics["lift_vs_random"] = round(metrics["alert_precision"] / y.mean(), 1)
    per_scenario = (df[df.scenario != "Normal"].groupby("scenario")["is_alert"].agg(["sum", "count"])
                    .assign(recall=lambda d: (d["sum"] / d["count"]).round(3)))
    metrics["recall_by_scenario"] = per_scenario["recall"].to_dict()
    return df, metrics


def main() -> None:
    df = pd.read_csv(DATA_PROCESSED / "features.csv", parse_dates=["timestamp"])
    df, metrics = score(df)
    df.to_csv(DATA_PROCESSED / "scored_transactions.csv", index=False)
    (DATA_PROCESSED / "model_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(df.risk_band.value_counts().to_string())


if __name__ == "__main__":
    main()
