"""Run the full pipeline end to end: data -> features -> AI scoring -> Power BI export -> preview image."""
import time

import detect
import export_powerbi
import generate_data
import make_preview
import run_features

STEPS = [
    ("1/5 Generate synthetic transactions", generate_data.main),
    ("2/5 Build behavioural features", run_features.main),
    ("3/5 Score with Isolation Forest + rule engine", detect.main),
    ("4/5 Export Power BI star schema", export_powerbi.main),
    ("5/5 Render dashboard preview", make_preview.main),
]

if __name__ == "__main__":
    t0 = time.time()
    for title, step in STEPS:
        print(f"\n=== {title} ===")
        step()
    print(f"\nDone in {time.time() - t0:.1f} s")
