// =====================================================================
//  Power Query (M) - load the exported star schema
//  1) Home -> Transform data -> New Parameter:  DataFolder (Text)
//     value example: C:\projects\bank-anomaly\powerbi\data\
//  2) New Blank Query -> Advanced Editor -> paste fnLoadCsv
//  3) For each table, New Blank Query:  = fnLoadCsv("fact_transactions.csv")
// =====================================================================

// ---------- fnLoadCsv ----------
(fileName as text) as table =>
let
    Source   = Csv.Document(
                   File.Contents(DataFolder & fileName),
                   [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
               ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Promoted

// ---------- fact_transactions (typed) ----------
let
    Source = fnLoadCsv("fact_transactions.csv"),
    Typed  = Table.TransformColumnTypes(
        Source,
        {
            {"date_key", Int64.Type}, {"timestamp", type datetime}, {"hour", Int64.Type},
            {"amount_try", type number}, {"is_foreign", Int64.Type}, {"is_new_device", Int64.Type},
            {"is_new_beneficiary", Int64.Type}, {"is_night", Int64.Type}, {"tx_count_1h", type number},
            {"amount_ratio_to_median", type number}, {"ml_score", type number}, {"rule_score", type number},
            {"risk_score", type number}, {"is_alert", Int64.Type}, {"is_fraud_label", Int64.Type}
        },
        "en-US"   // the CSV uses a dot as decimal separator
    )
in
    Typed

// ---------- dim_date (typed) ----------
let
    Source = fnLoadCsv("dim_date.csv"),
    Typed  = Table.TransformColumnTypes(
        Source,
        {{"date_key", Int64.Type}, {"date", type date}, {"year", Int64.Type},
         {"month_no", Int64.Type}, {"week_no", Int64.Type}, {"is_weekend", Int64.Type}},
        "en-US"
    )
in
    Typed

// ---------- other tables ----------
// dim_customer     = fnLoadCsv("dim_customer.csv")
// dim_rule         = fnLoadCsv("dim_rule.csv")
// dim_risk_band    = fnLoadCsv("dim_risk_band.csv")
// bridge_rule_hits = fnLoadCsv("bridge_rule_hits.csv")
// model_metrics    = fnLoadCsv("model_metrics.csv")
// scenario_recall  = fnLoadCsv("scenario_recall.csv")
