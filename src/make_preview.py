"""Render a static preview of the dashboard (for the README) from the exported Power BI tables.

This is a Python/matplotlib rendering of the same numbers the Power BI report
shows, so the repository has a visual even for readers without Power BI.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec

from config import DATA_PROCESSED, IMAGES_DIR, POWERBI_DIR

NAVY, RED, ORANGE, YELLOW, GREY, INK, MUTED = "#1D4E89", "#B42318", "#E8590C", "#F2C94C", "#9AA5B1", "#1F2933", "#52606D"
BAND_COLORS = {"Critical": RED, "High": ORANGE, "Medium": YELLOW, "Low": GREY}


def num(x: float, dec: int = 0) -> str:
    return f"{x:,.{dec}f}"


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    d = POWERBI_DIR / "data"
    f = pd.read_csv(d / "fact_transactions.csv", parse_dates=["timestamp"])
    hits = pd.read_csv(d / "bridge_rule_hits.csv")
    rules = pd.read_csv(d / "dim_rule.csv")
    m = json.loads((DATA_PROCESSED / "model_metrics.json").read_text())

    alerts = f[f.is_alert == 1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#CBD2D9", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(16, 9), dpi=110, facecolor="white")
    gs = GridSpec(3, 6, figure=fig, height_ratios=[0.55, 1.35, 1.45], hspace=0.55, wspace=0.45,
                  left=0.04, right=0.98, top=0.88, bottom=0.05)
    fig.text(0.04, 0.955, "Bank Transaction Risk Monitor", fontsize=20, weight="bold", color=INK)
    fig.text(0.04, 0.92, "AI anomaly detection (Isolation Forest + rule engine) · synthetic data, 2025 · "
             "static preview of the Power BI report", fontsize=11, color=MUTED)

    kpis = [("Transactions", num(len(f))), ("Alerts", num(len(alerts))),
            ("Critical alerts", num((alerts.risk_band == "Critical").sum())),
            ("Amount at risk", f"₺{num(alerts.amount_try.sum() / 1e6, 1)} M"),
            ("Alert precision", f"{num(100 * m['alert_precision'], 1)}%"),
            ("Detection rate", f"{num(100 * m['alert_recall'], 1)}%")]
    for i, (label, val) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i]); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#F5F7FA", zorder=0))
        ax.text(0.07, 0.68, label, fontsize=11, color=MUTED, transform=ax.transAxes)
        ax.text(0.07, 0.18, val, fontsize=20, weight="bold", color=NAVY if i < 4 else INK, transform=ax.transAxes)

    # Alerts per month
    ax = fig.add_subplot(gs[1, :3])
    monthly = alerts.groupby(alerts.timestamp.dt.month).size().reindex(range(1, 13), fill_value=0)
    ax.bar(monthly.index, monthly.values, color=NAVY, width=0.65)
    for x, v in monthly.items():
        ax.text(x, v + 1, str(v), ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title("Alerts per month", loc="left", fontsize=13, color=INK, weight="bold")

    # Alerts by typology
    ax = fig.add_subplot(gs[1, 3:])
    typ = (hits.merge(rules[["rule_code", "typology"]], on="rule_code")
           .merge(alerts[["transaction_id"]], on="transaction_id")
           .drop_duplicates(["transaction_id", "typology"]).groupby("typology").size().sort_values())
    ax.barh(typ.index, typ.values, color=[RED if v == typ.max() else GREY for v in typ.values], height=0.6)
    for y, v in enumerate(typ.values):
        ax.text(v + 3, y, str(v), va="center", fontsize=10, color=INK)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_title("Alerts by risk typology (an alert can hit several)", loc="left", fontsize=13, color=INK, weight="bold")

    # Alert queue table
    ax = fig.add_subplot(gs[2, :4]); ax.axis("off")
    ax.set_title("Alert queue · top 6 by risk score", loc="left", fontsize=13, color=INK, weight="bold")
    top = alerts.sort_values("risk_score", ascending=False).head(6)
    cols = ["ID", "Customer", "Type", "Amount (TRY)", "Risk", "Reason (first rule)"]
    y0 = 0.9
    xs = [0.0, 0.1, 0.21, 0.42, 0.55, 0.64]
    for x, c in zip(xs, cols):
        ax.text(x, y0, c, fontsize=10, weight="bold", color=MUTED, transform=ax.transAxes)
    for k, r in enumerate(top.itertuples()):
        y = y0 - 0.14 * (k + 1)
        vals = [r.transaction_id, r.customer_id, r.transaction_type.replace("Card Purchase", "Card"),
                num(r.amount_try, 2), f"{r.risk_score:.0f}", r.alert_reason_en.split(" | ")[0][:46]]
        for x, v in zip(xs, vals):
            ax.text(x, y, v, fontsize=10, color=INK, transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((0.535, y - 0.02), 0.012, 0.08, color=BAND_COLORS[r.risk_band], transform=ax.transAxes))

    # Detection rate by scenario
    ax = fig.add_subplot(gs[2, 4:])
    rec = pd.Series(m["recall_by_scenario"]).sort_values()
    labels = [s.replace("_", " ").title() for s in rec.index]
    ax.barh(labels, rec.values * 100, color=[NAVY if v >= 0.8 else ORANGE for v in rec.values], height=0.6)
    for y, v in enumerate(rec.values):
        ax.text(v * 100 + 2, y, f"{num(v * 100)}%", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 115); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_title("Detection rate by fraud scenario", loc="left", fontsize=13, color=INK, weight="bold")

    out = IMAGES_DIR / "dashboard_preview.png"
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
