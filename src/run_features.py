"""Build the behavioural feature table from the raw synthetic data."""
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW
from features import build_features


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    tx = pd.read_csv(DATA_RAW / "transactions.csv")
    customers = pd.read_csv(DATA_RAW / "customers.csv")
    df = build_features(tx, customers)
    df.to_csv(DATA_PROCESSED / "features.csv", index=False)
    print(f"features: {df.shape}")


if __name__ == "__main__":
    main()
