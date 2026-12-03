"""Generate a realistic, fully synthetic retail-banking transaction dataset.

No real customer data is used. Normal behaviour is simulated per customer
(segment, home city, devices, known beneficiaries, typical spend), then four
well-known fraud / AML patterns are injected and labelled so the unsupervised
model can be evaluated honestly afterwards.

Injected scenarios
------------------
AMOUNT_SPIKE      one payment 8-30x the customer's typical amount
ACCOUNT_TAKEOVER  new device, night time, 2-4 rapid transfers to new beneficiaries
CARD_TESTING      burst of 5-8 small online card payments abroad within minutes
STRUCTURING       3-6 transfers just under the reporting threshold within 48 hours
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ANOMALY_CUSTOMER_SHARE,
    DATA_RAW,
    END_DATE,
    N_CUSTOMERS,
    REPORT_START,
    REPORTING_THRESHOLD_TRY,
    SEED,
    START_DATE,
)

rng = np.random.default_rng(SEED)

CITIES = ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya", "Kocaeli", "Konya", "Adana", "Gaziantep", "Kayseri"]
CITY_WEIGHTS = np.array([0.38, 0.14, 0.10, 0.07, 0.06, 0.06, 0.05, 0.05, 0.05, 0.04])
FOREIGN_COUNTRIES = ["Germany", "Netherlands", "United Kingdom", "Cyprus", "Bulgaria", "Malta"]

SEGMENTS = {
    #           share, monthly tx mean, typical amount (TRY, lognormal median)
    "Retail":  (0.70, 3.0, 900),
    "Premium": (0.20, 4.0, 3500),
    "SME":     (0.10, 4.5, 12000),
}

CHANNEL_TYPES = {
    "Mobile":   ["Card Purchase (Online)", "EFT/FAST Transfer", "Bill Payment"],
    "Internet": ["Card Purchase (Online)", "EFT/FAST Transfer", "Bill Payment"],
    "POS":      ["Card Purchase (In-store)"],
    "ATM":      ["ATM Withdrawal"],
    "Branch":   ["EFT/FAST Transfer", "Cash Withdrawal"],
}
CHANNEL_WEIGHTS = {"Mobile": 0.42, "Internet": 0.10, "POS": 0.33, "ATM": 0.11, "Branch": 0.04}
TYPE_AMOUNT_MULT = {
    "Card Purchase (Online)": 0.8,
    "Card Purchase (In-store)": 0.6,
    "EFT/FAST Transfer": 2.2,
    "Bill Payment": 0.7,
    "ATM Withdrawal": 1.0,
    "Cash Withdrawal": 3.0,
}
MERCHANTS = ["Grocery", "Fuel", "Restaurants", "Electronics", "Clothing", "Travel", "Health", "Utilities", "Entertainment"]

START = pd.Timestamp(START_DATE)
SPAN_SECONDS = int((pd.Timestamp(END_DATE) + pd.Timedelta(days=1) - START).total_seconds())


def _daytime_hour(n: int) -> np.ndarray:
    """Hours drawn from a realistic daily activity curve (peak 10:00-21:00)."""
    weights = np.array([0.5, 0.3, 0.2, 0.15, 0.15, 0.3, 0.8, 2, 3.5, 4.5, 5.5, 6, 6.2, 6, 5.8, 5.8,
                        6, 6.3, 6.5, 6.6, 6.2, 5, 3, 1.5])
    return rng.choice(24, size=n, p=weights / weights.sum())


def make_customers() -> pd.DataFrame:
    seg_names = list(SEGMENTS)
    seg_share = np.array([SEGMENTS[s][0] for s in seg_names])
    segments = rng.choice(seg_names, size=N_CUSTOMERS, p=seg_share)
    typical = np.array([SEGMENTS[s][2] for s in segments]) * rng.lognormal(0, 0.35, N_CUSTOMERS)
    rate = np.array([SEGMENTS[s][1] for s in segments]) * rng.gamma(4, 0.25, N_CUSTOMERS)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
        "segment": segments,
        "home_city": rng.choice(CITIES, size=N_CUSTOMERS, p=CITY_WEIGHTS),
        "age_band": rng.choice(["18-25", "26-35", "36-45", "46-55", "56+"], size=N_CUSTOMERS,
                               p=[0.14, 0.27, 0.25, 0.19, 0.15]),
        "tenure_years": rng.integers(0, 21, N_CUSTOMERS),
        "typical_amount_try": typical.round(2),
        "monthly_tx_rate": rate.round(2),
        "n_devices": rng.choice([1, 2, 3], size=N_CUSTOMERS, p=[0.55, 0.38, 0.07]),
        "n_beneficiaries": rng.integers(1, 7, N_CUSTOMERS),
    })


def make_normal_transactions(customers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    channels = list(CHANNEL_WEIGHTS)
    ch_p = np.array(list(CHANNEL_WEIGHTS.values()))
    for c in customers.itertuples(index=False):
        n = rng.poisson(c.monthly_tx_rate * SPAN_SECONDS / 86400 / 30.4)
        if n == 0:
            continue
        days = rng.integers(0, SPAN_SECONDS // 86400, n)
        hours = _daytime_hour(n)
        if rng.random() < 0.06:  # "night owl" customers: legit activity after midnight
            night = rng.random(n) < 0.25
            hours[night] = rng.integers(0, 5, night.sum())
        secs = rng.integers(0, 3600, n)
        ts = START + pd.to_timedelta(days * 86400 + hours * 3600 + secs, unit="s")
        ch = rng.choice(channels, size=n, p=ch_p)
        devices = [f"{c.customer_id}-D{k}" for k in range(1, c.n_devices + 1)]
        bens = [f"B{c.customer_id[1:]}{k}" for k in range(1, c.n_beneficiaries + 1)]
        for i in range(n):
            ttype = rng.choice(CHANNEL_TYPES[ch[i]])
            amount = c.typical_amount_try * TYPE_AMOUNT_MULT[ttype] * rng.lognormal(0, 0.55)
            if rng.random() < 0.008:  # legit big-ticket purchase / deposit (hard negative)
                amount *= rng.uniform(4, 15)
            if c.segment == "SME" and ttype == "EFT/FAST Transfer" and rng.random() < 0.05:
                amount = rng.uniform(0.8, 1.2) * REPORTING_THRESHOLD_TRY  # legit supplier payment
            away = rng.random()
            if away < 0.92:
                city, country = c.home_city, "Turkey"
            elif away < 0.995:
                city, country = rng.choice(CITIES), "Turkey"
            else:
                city, country = "-", rng.choice(FOREIGN_COUNTRIES)
            digital = ch[i] in ("Mobile", "Internet")
            device = (rng.choice(devices) if rng.random() > 0.01 else f"{c.customer_id}-NEW{rng.integers(1e6)}") if digital else None
            ben = None
            if ttype == "EFT/FAST Transfer":
                ben = rng.choice(bens) if rng.random() > 0.06 else f"BN{rng.integers(1e8)}"
            rows.append((ts[i], c.customer_id, ch[i], ttype,
                         rng.choice(MERCHANTS) if ttype.startswith("Card") else None,
                         round(float(amount), 2), city, country, device, ben, "Normal"))
        # Legit trip abroad: a cluster of card payments in another country (hard negative)
        if rng.random() < 0.05:
            t = START + pd.Timedelta(seconds=int(rng.integers(0, SPAN_SECONDS - 86400 * 7)))
            country = rng.choice(FOREIGN_COUNTRIES)
            for _ in range(rng.integers(3, 11)):
                t += pd.Timedelta(minutes=int(rng.integers(20, 900)))
                ttype = rng.choice(["Card Purchase (Online)", "Card Purchase (In-store)"], p=[0.3, 0.7])
                rows.append((t, c.customer_id, "Mobile" if ttype.endswith("(Online)") else "POS", ttype,
                             rng.choice(["Travel", "Restaurants", "Clothing"]),
                             round(float(c.typical_amount_try * rng.lognormal(0, 0.6)), 2), "-", country,
                             f"{c.customer_id}-D1" if ttype.endswith("(Online)") else None, None, "Normal"))
        # Legit shopping-mall burst: several POS payments within ~30 minutes (hard negative)
        if rng.random() < 0.08:
            t = START + pd.Timedelta(seconds=int(rng.integers(0, SPAN_SECONDS - 86400)))
            t = t.normalize() + pd.Timedelta(hours=int(rng.integers(11, 20)))
            for _ in range(rng.integers(3, 5)):
                t += pd.Timedelta(minutes=int(rng.integers(3, 12)))
                rows.append((t, c.customer_id, "POS", "Card Purchase (In-store)", rng.choice(MERCHANTS),
                             round(float(c.typical_amount_try * 0.6 * rng.lognormal(0, 0.5)), 2),
                             c.home_city, "Turkey", None, None, "Normal"))
    return pd.DataFrame(rows, columns=[
        "timestamp", "customer_id", "channel", "transaction_type", "merchant_category",
        "amount_try", "city", "country", "device_id", "beneficiary_id", "scenario"])


def inject_anomalies(customers: pd.DataFrame) -> pd.DataFrame:
    n_victims = int(N_CUSTOMERS * ANOMALY_CUSTOMER_SHARE)
    victims = customers.sample(n_victims, random_state=SEED)
    scenarios = rng.choice(["AMOUNT_SPIKE", "ACCOUNT_TAKEOVER", "CARD_TESTING", "STRUCTURING"],
                           size=n_victims, p=[0.30, 0.25, 0.25, 0.20])
    rows = []
    for c, sc in zip(victims.itertuples(index=False), scenarios):
        report_offset = int((pd.Timestamp(REPORT_START) - START).total_seconds())
        t0 = START + pd.Timedelta(seconds=int(rng.integers(report_offset, SPAN_SECONDS - 86400 * 3)))
        if sc == "AMOUNT_SPIKE":
            ttype = rng.choice(["EFT/FAST Transfer", "Card Purchase (Online)"])
            amt = c.typical_amount_try * rng.uniform(4, 15) * TYPE_AMOUNT_MULT[ttype]
            t = t0.normalize() + pd.Timedelta(hours=int(rng.integers(9, 22)), minutes=int(rng.integers(60)))
            rows.append((t, c.customer_id, "Mobile", ttype, "Electronics" if ttype.startswith("Card") else None,
                         round(amt, 2), c.home_city, "Turkey", f"{c.customer_id}-D1",
                         f"BN{rng.integers(1e8)}" if ttype.startswith("EFT") else None, sc))
        elif sc == "ACCOUNT_TAKEOVER":
            night = rng.random() < 0.5  # half of takeovers happen in normal daytime hours
            hour = int(rng.integers(0, 5)) if night else int(rng.integers(8, 23))
            t = t0.normalize() + pd.Timedelta(hours=hour, minutes=int(rng.integers(60)))
            dev = f"{c.customer_id}-ATO{rng.integers(1e6)}"
            for _ in range(rng.integers(1, 4)):
                t += pd.Timedelta(minutes=int(rng.integers(3, 30)))
                amt = max(c.typical_amount_try * rng.uniform(2, 8), 3_000)
                rows.append((t, c.customer_id, "Mobile", "EFT/FAST Transfer", None, round(amt, 2),
                             rng.choice(CITIES), "Turkey", dev, f"BN{rng.integers(1e8)}", sc))
        elif sc == "CARD_TESTING":
            t = t0
            abroad = rng.random() < 0.6  # 40% of card testing uses domestic merchants
            country = rng.choice(FOREIGN_COUNTRIES) if abroad else "Turkey"
            city = "-" if abroad else c.home_city
            dev = f"{c.customer_id}-CT{rng.integers(1e6)}"
            for _ in range(rng.integers(3, 7)):
                t += pd.Timedelta(seconds=int(rng.integers(30, 600)))
                rows.append((t, c.customer_id, "Internet", "Card Purchase (Online)", "Entertainment",
                             round(float(rng.uniform(5, 60)), 2), city, country, dev, None, sc))
        else:  # STRUCTURING
            t = t0.normalize() + pd.Timedelta(hours=10)
            for _ in range(rng.integers(3, 7)):
                t += pd.Timedelta(hours=int(rng.integers(2, 10)))
                amt = rng.uniform(0.80, 0.995) * REPORTING_THRESHOLD_TRY
                rows.append((t, c.customer_id, rng.choice(["Mobile", "Internet"]), "EFT/FAST Transfer", None,
                             round(amt, 2), c.home_city, "Turkey", f"{c.customer_id}-D1", f"BN{rng.integers(1e8)}", sc))
    return pd.DataFrame(rows, columns=[
        "timestamp", "customer_id", "channel", "transaction_type", "merchant_category",
        "amount_try", "city", "country", "device_id", "beneficiary_id", "scenario"])


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    customers = make_customers()
    tx = pd.concat([make_normal_transactions(customers), inject_anomalies(customers)], ignore_index=True)
    tx = tx.sort_values(["timestamp", "customer_id"]).reset_index(drop=True)
    tx.insert(0, "transaction_id", [f"T{i:07d}" for i in range(1, len(tx) + 1)])
    tx["is_fraud_label"] = (tx["scenario"] != "Normal").astype(int)
    customers.to_csv(DATA_RAW / "customers.csv", index=False)
    tx.to_csv(DATA_RAW / "transactions.csv", index=False)
    print(f"customers: {len(customers):,}  transactions: {len(tx):,}  "
          f"labelled anomalies: {tx.is_fraud_label.sum():,} ({tx.is_fraud_label.mean():.2%})")
    print(tx.scenario.value_counts().to_string())


if __name__ == "__main__":
    main()
