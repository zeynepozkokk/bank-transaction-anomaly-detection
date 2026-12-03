<div align="center">

# Bank Transaction Anomaly Detection with AI + Power BI

**Unsupervised AI that finds suspicious banking transactions, explains each alert in plain language, and feeds an analyst dashboard in Power BI.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Star%20schema%20%2B%20DAX-F2C811?logo=powerbi&logoColor=black)
![Tests](https://img.shields.io/badge/tests-5%20passing-2F9E44)
![License](https://img.shields.io/badge/license-MIT-blue)

![Dashboard preview](docs/images/dashboard_preview.png)
<sub>Static preview rendered in Python from the same tables the Power BI report uses.</sub>

</div>

---

## The business problem

A bank processes thousands of transactions every hour, and only a tiny fraction of them are fraud or money laundering. Fraud analysts cannot review everything. They need:

1. **A short, ranked work list.** Which 1% of transactions should a human look at today?
2. **A reason for every alert.** Analysts, auditors and regulators will not accept a black box.
3. **One view for management.** Volume at risk, trends, and how well the system performs.

This project builds all three, end to end.

## Results at a glance

| | |
| --- | --- |
| Transactions scored (2025) | **61,754** |
| Alerts sent to analysts (top 1%) | **619** |
| Share of known anomalies caught | **92.4%** (208 of 225) |
| Alert precision | **33.6%**: about 1 in 3 alerts is a real case |
| Lift vs. random review | **92x** (base rate is only 0.36%) |
| Alerts with a human-readable reason | **100%** |

> ⚠️ All data is **synthetic**. Synthetic fraud is easier to catch than real fraud, so these numbers show that the method works, not how it would perform at a real bank. See [Limitations](#limitations-and-honest-notes).

## How it works

```mermaid
flowchart LR
    A[Synthetic data generator<br/>1,500 customers<br/>15 months] --> B[Behavioural features<br/>customer's own history only]
    B --> C[Isolation Forest<br/>unsupervised AI]
    B --> D[Rule engine<br/>9 known typologies]
    C --> E{Hybrid risk score<br/>0.8 x ML + 0.2 x rules}
    D --> E
    D --> F[Reason codes<br/>EN + TR]
    E --> G[Risk band + alert queue<br/>top 1%]
    F --> G
    G --> H[Power BI star schema<br/>+ DAX measures]
    H --> I[Dashboard<br/>4 pages]
```

### 1. Data: realistic, fully synthetic
`src/generate_data.py` simulates 1,500 customers (Retail, Premium, SME) across 10 Turkish cities, each with their own typical spend, devices, known beneficiaries and activity rate. Oct–Dec 2024 is a **warm-up period** that builds behavioural history. Results cover **calendar year 2025**.

Four fraud and AML typologies are injected and labelled, **only so the model can be evaluated**. The model never sees the labels:

| Scenario | What happens | Count |
| --- | --- | ---: |
| Account takeover | New device, 1–3 quick transfers to new beneficiaries; half of them at night | 29 |
| Card testing | 3–6 tiny online card payments within minutes, abroad or domestic | 100 |
| Structuring (AML) | 3–6 transfers at 80–99.5% of the 50,000 TRY reporting threshold within 48 h | 73 |
| Amount spike | One payment 4–15x the customer's typical amount | 23 |

To keep the task honest, the data also contains **hard negatives**: legitimate behaviour that looks suspicious. Examples are big-ticket purchases, trips abroad, "night owl" customers, shopping-mall bursts and SME supplier payments close to the threshold.

### 2. Features: what a fraud analyst would look at
Every feature uses **only the customer's own past** (expanding and rolling windows), so a score can be produced the moment a transaction arrives. A unit test checks that a future transaction never changes an earlier score.

| Feature | Catches |
| --- | --- |
| `amount_ratio_to_median`, `amount_zscore_customer` | Spend far above this customer's normal |
| `tx_count_1h`, `tx_count_24h`, `amount_sum_24h_log`, `log_secs_since_prev` | Velocity / bursts |
| `is_new_device`, `is_new_beneficiary` | Account takeover |
| `is_night`, `is_foreign`, `is_away_from_home` | Context anomalies |
| `near_threshold`, `near_threshold_48h` | Structuring under a reporting limit |

### 3. Model: AI ranks, rules explain
* **Isolation Forest** (300 trees, scikit-learn) learns what normal looks like without any labels and scores how easy each transaction is to isolate.
* A **rule engine** of 9 typology rules gives points and a **reason code** in English and Turkish, for example *"Amount 81x the customer's usual amount | 48 saatte 3 eşik-altı transfer"*.
* **Hybrid risk score** = 0.8 × ML score + 0.2 × rule score. The weight was chosen with a small grid search (below).
* **Alert queue** = top 1% of transactions, set by analyst capacity. Risk bands: *Critical ≥ 75 · High = in the alert queue · Medium ≥ 40 · Low*.

### 4. Power BI: from score to decision
`src/export_powerbi.py` writes a clean **star schema**: a fact table, date, customer, rule and risk-band dimensions, and a bridge table for rule hits. The [`powerbi/`](powerbi/) folder contains:

* [`load_data.pq`](powerbi/load_data.pq): Power Query loader with a folder parameter
* [`measures.dax`](powerbi/measures.dax): 20 DAX measures (alert rate, amount at risk, precision, detection rate, lift, MoM change)
* [`theme.json`](powerbi/theme.json): report theme
* [`REPORT_SPEC.md`](powerbi/REPORT_SPEC.md): data model and 4-page layout: **Executive overview · Alert queue · Customer 360 (drill-through) · Model performance**

## Model results

Evaluated on 2025 against the injected labels:

| Approach | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| Rules only | 0.938 | 0.414 |
| Isolation Forest only | 0.997 | 0.866 |
| **Hybrid (used)** | **0.997** | **0.853** |

**Choosing the ML/rule weight** (alert queue = top 1%):

| ML weight | PR-AUC | Alert precision | Detection rate |
| ---: | ---: | ---: | ---: |
| 1.0 | 0.866 | 33.4% | 92.0% |
| 0.9 | 0.868 | 33.7% | 92.9% |
| **0.8** | **0.853** | **33.6%** | **92.4%** |
| 0.7 | 0.825 | 33.4% | 92.0% |
| 0.6 | 0.781 | 32.8% | 90.2% |

The rules alone are weak rankers: PR-AUC 0.41, against 0.87 for the AI. They are kept because they make every alert explainable. At the operating point, the hybrid catches as much as the pure ML model.

**Detection rate by scenario:** Account takeover 96.6% · Card testing 96.0% · Structuring 95.9% · **Amount spike 60.9%**

### Error analysis
* **Missed amount spikes (9 of 23)** look like legitimate big-ticket purchases: about 10x the customer's median, daytime, known device. Telling them apart needs context the data does not have, such as merchant risk or a customer confirmation.
* **False positives (411)**: 56% are amounts at least 4x the customer's median (legitimate large purchases) and 20% are payments abroad (trips). Both are exactly the hard negatives built into the data.

## Quick start

```bash
git clone https://github.com/zeynepozkokk/bank-transaction-anomaly-detection.git
cd bank-transaction-anomaly-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/pipeline.py      # data -> features -> AI scoring -> Power BI export -> preview (~20 s)
pytest -q                   # 5 tests
```

The Power BI tables are already committed in `powerbi/data/`, so you can build the report without running Python. Follow [`powerbi/REPORT_SPEC.md`](powerbi/REPORT_SPEC.md).

## Project structure

```
├── src/
│   ├── config.py            # all parameters in one place
│   ├── generate_data.py     # synthetic customers, transactions, injected scenarios
│   ├── features.py          # leakage-free behavioural features
│   ├── run_features.py
│   ├── detect.py            # Isolation Forest + rule engine + reason codes + evaluation
│   ├── export_powerbi.py    # star schema for Power BI
│   ├── make_preview.py      # dashboard preview image
│   └── pipeline.py          # runs everything
├── data/
│   ├── raw/                 # customers.csv, transactions.csv
│   └── processed/           # model_metrics.json (large files are re-created)
├── powerbi/
│   ├── data/                # fact + dimension tables
│   ├── load_data.pq · measures.dax · theme.json · REPORT_SPEC.md
├── docs/images/
└── tests/test_pipeline.py
```

## Limitations and honest notes
* **Synthetic data.** Real fraud is rarer, more adaptive and noisier, so real-world precision would be lower.
* **Weights tuned on the same labels** that are used for evaluation. A real deployment needs a separate validation period.
* **Isolation Forest is retrained on the full year.** In production it would be trained on past data and retrained on a schedule, with drift monitoring.

## Next steps
- [ ] Add a supervised model (e.g. gradient boosting) once confirmed fraud labels exist, and compare it with the unsupervised baseline
- [ ] Per-alert feature attributions (SHAP) next to the rule reason codes
- [ ] GenAI analyst assistant: turn an alert's reason codes and customer history into a one-paragraph case summary
- [ ] Analyst feedback loop: confirmed or false alarm → retraining data
- [ ] Streaming version (score each transaction on arrival)

---

## Türkçe özet

Bu proje, banka işlem verisinde **yapay zekâ ile anomali (şüpheli işlem) tespiti** yapar ve sonuçları **Power BI** paneline taşır.

* **Veri:** 1.500 müşterinin 15 aylık işlemleri tamamen sentetiktir; gerçek müşteri verisi yoktur. Hesap ele geçirme, kart testi, eşik altı bölme (yapılandırma) ve tutar sıçraması senaryoları eklendi. Model zorlansın diye "şüpheli görünen ama normal" işlemler de var: yurt dışı tatil, büyük alışveriş, gece aktif müşteriler.
* **Model:** Isolation Forest (etiketsiz öğrenen yapay zekâ) riski sıralar, 9 kurallık motor her alarmın nedenini Türkçe ve İngilizce açıklar. Örnek: *"48 saatte 3 eşik-altı transfer"*.
* **Sonuç:** İşlemlerin %1'i analist kuyruğuna gidiyor ve bilinen anormal işlemlerin **%92,4'ü** yakalanıyor. Her 3 alarmdan 1'i gerçek vaka; bu, rastgele incelemeye göre **92 kat** daha verimli.
* **Power BI:** Yıldız şema, 20 DAX ölçüsü, Power Query yükleyicisi ve 4 sayfalık rapor tasarımı (Yönetici özeti · Alarm kuyruğu · Müşteri 360 · Model performansı).

## Author

**Zeynep**, Industrial Engineer · Data & Business Intelligence · ERP (SAP MM) · SQL
GitHub: [@zeynepozkokk](https://github.com/zeynepozkokk)

## License
[MIT](LICENSE)
