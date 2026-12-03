# Power BI report: build guide and page specification

Everything the report needs is in this folder:

| File | Purpose |
| --- | --- |
| `data/*.csv` | Star schema exported by `src/export_powerbi.py` |
| `load_data.pq` | Power Query (M) loader with a `DataFolder` parameter |
| `measures.dax` | All DAX measures |
| `theme.json` | Report colour theme (View → Themes → Browse for themes) |

Build time: about 20 minutes in Power BI Desktop.

## 1. Data model

```mermaid
erDiagram
    dim_date        ||--o{ fact_transactions : "date_key"
    dim_customer    ||--o{ fact_transactions : "customer_id"
    dim_risk_band   ||--o{ fact_transactions : "risk_band"
    fact_transactions ||--o{ bridge_rule_hits : "transaction_id"
    dim_rule        ||--o{ bridge_rule_hits : "rule_code"
```

* All relationships: many-to-one, single direction.
* `dim_date`: **Mark as date table** on `date`.
* `fact_transactions[risk_band]`: **Sort by column** → `dim_risk_band[sort_order]`.
* `dim_date[month]`: Sort by `month_no`.
* `bridge_rule_hits` → `fact_transactions`: keep single direction. The `Alerts Triggering Rule` measure turns on both directions only inside that one calculation (`CROSSFILTER`).

## 2. Pages

### Page 1: Executive overview
| Visual | Fields |
| --- | --- |
| 6 KPI cards | `Total Transactions`, `Alerts`, `Alert Rate %`, `Amount at Risk TRY`, `Alert Precision %`, `Detection Rate %` |
| Line chart | Axis `dim_date[month]` · Values `Alerts`, secondary `Alert Rate %` |
| Clustered bar | Axis `dim_rule[typology]` · Value `Alerts Triggering Rule` |
| Stacked column | Axis `fact_transactions[channel]` · Legend `risk_band` · Value `Total Transactions` (filter: risk band ≠ Low) |
| Slicers | `dim_date[month]`, `dim_customer[segment]`, `fact_transactions[channel]` |

### Page 2: Alert queue (analyst work list)
| Visual | Fields |
| --- | --- |
| Table | `transaction_id`, `timestamp`, `customer_id`, `transaction_type`, `amount_try`, `risk_score`, `risk_band`, `alert_reason_tr` (or `_en`) |
| | Visual filter: `is_alert = 1` · Sort: `risk_score` desc |
| | Conditional formatting: `risk_band` background → field value `Risk Band Color` |
| Matrix | Rows `hour` · Columns `dim_date[weekday]` · Value `Alerts` (heatmap: conditional formatting, background colour scale) |
| Drill-through | Right-click a customer → **Customer 360** page |

### Page 3: Customer 360 (drill-through on `customer_id`)
| Visual | Fields |
| --- | --- |
| Multi-row card | `dim_customer[segment]`, `home_city`, `tenure_years`, `typical_amount_try` |
| Scatter | X `timestamp` · Y `amount_try` · Legend `risk_band` |
| Table | The customer's transactions with `alert_reason_tr` |

### Page 4: Model performance
| Visual | Fields |
| --- | --- |
| Cards | `True Positives`, `False Positives`, `Lift vs Random` |
| Bar | `scenario_recall[scenario]` · `scenario_recall[recall]` |
| Table | `model_metrics` (ROC-AUC / PR-AUC: ML only vs rules only vs hybrid) |
| Histogram | `risk_score` binned (size 5) · Legend `is_fraud_label` |

> The `is_fraud_label` / `scenario` columns exist only because the data is synthetic.
> In production they would come from confirmed fraud cases and chargebacks, not from the model.
