import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

network = pd.read_csv(
    BASE_DIR / "data/raw/network_performance.csv"
)

customers = pd.read_csv(
    BASE_DIR / "data/raw/customer_experience.csv"
)

print("\nNETWORK DATA")
print(network.head())

print("\nNETWORK INFORMATION")
print(network.info())

print("\nNETWORK STATISTICS")
print(network.describe())

print("\nCUSTOMER DATA")
print(customers.head())

print("\nCUSTOMER EXPERIENCE DISTRIBUTION")
print(customers["churn_risk"].value_counts())

print("\nCUSTOMER SEGMENT DISTRIBUTION")
print(customers["customer_segment"].value_counts())
