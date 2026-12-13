import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = [
    "Dar es Salaam",
    "Arusha",
    "Mwanza",
    "Dodoma",
    "Mbeya",
    "Morogoro",
    "Tanga",
    "Zanzibar",
    "Kilimanjaro",
    "Iringa",
]

TECHNOLOGIES = ["3G", "4G", "5G"]

NUMBER_OF_SITES = 100
NUMBER_OF_DAYS = 45
NUMBER_OF_CUSTOMERS = 30000

# --------------------------------------------------
# 1. GENERATE NETWORK SITES
# --------------------------------------------------

sites = []

for i in range(1, NUMBER_OF_SITES + 1):

    technology = np.random.choice(
        TECHNOLOGIES,
        p=[0.15, 0.65, 0.20]
    )

    sites.append({
        "site_id": f"SITE{i:03d}",
        "cell_id": f"CELL{i:04d}",
        "region": REGIONS[(i - 1) % len(REGIONS)],
        "technology": technology,
        "base_capacity": {
            "3G": 15,
            "4G": 100,
            "5G": 500
        }[technology],

        # Some sites consistently perform poorly.
        "problem_site": i <= 15
    })

sites_df = pd.DataFrame(sites)

# --------------------------------------------------
# 2. GENERATE NETWORK PERFORMANCE
# --------------------------------------------------

timestamps = pd.date_range(
    end=pd.Timestamp.now().floor("h"),
    periods=NUMBER_OF_DAYS * 24,
    freq="h"
)

records = []

for site in sites_df.itertuples(index=False):

    for timestamp in timestamps:

        hour = timestamp.hour

        # Simulate network traffic.
        # Peak hours: morning, afternoon and evening.
        peak_factor = {
            7: 0.65,
            8: 0.75,
            12: 0.70,
            13: 0.75,
            18: 0.95,
            19: 1.00,
            20: 0.95,
            21: 0.85
        }.get(hour, 0.35)

        active_users = int(
            np.random.uniform(100, 500) * peak_factor
            + np.random.uniform(50, 150)
        )

        # Problem sites have additional congestion.
        congestion_factor = (
            1.7 if site.problem_site and peak_factor >= 0.70
            else 1.0
        )

        traffic_load = (
            active_users / 400
        ) * congestion_factor

        # Network performance metrics.
        download_speed = (
            site.base_capacity * 0.35
        ) / max(traffic_load, 0.5)

        download_speed *= np.random.uniform(0.75, 1.15)

        download_speed = max(
            0.5,
            min(download_speed, site.base_capacity)
        )

        upload_speed = download_speed * np.random.uniform(
            0.15, 0.35
        )

        latency = (
            25 + (traffic_load * 35)
            + np.random.uniform(0, 15)
        )

        packet_loss = (
            0.1 + max(0, traffic_load - 1) * 1.5
            + np.random.uniform(0, 0.5)
        )

        call_drop_rate = (
            0.2 + max(0, traffic_load - 1) * 1.2
            + np.random.uniform(0, 0.4)
        )

        availability = (
            99.9 - max(0, traffic_load - 1) * 0.8
            - np.random.uniform(0, 0.15)
        )

        # Introduce occasional network outages.
        if np.random.random() < 0.005:

            availability = np.random.uniform(90, 96)
            download_speed *= 0.2
            latency *= 2
            packet_loss += 3

        records.append({
            "timestamp": timestamp,
            "region": site.region,
            "site_id": site.site_id,
            "cell_id": site.cell_id,
            "technology": site.technology,
            "active_users": active_users,
            "download_speed_mbps": round(download_speed, 2),
            "upload_speed_mbps": round(upload_speed, 2),
            "latency_ms": round(latency, 2),
            "packet_loss_pct": round(packet_loss, 2),
            "call_drop_rate_pct": round(call_drop_rate, 2),
            "availability_pct": round(
                np.clip(availability, 90, 100), 2
            ),
            "data_traffic_gb": round(
                active_users * np.random.uniform(0.01, 0.08), 2
            )
        })

network_df = pd.DataFrame(records)

# Save network data.
network_df.to_csv(
    RAW_DIR / "network_performance.csv",
    index=False
)

print("Network performance dataset generated.")
print(f"Records: {len(network_df):,}")

# --------------------------------------------------
# 3. GENERATE CUSTOMER EXPERIENCE
# --------------------------------------------------

# Calculate average network performance for each cell.
cell_performance = (
    network_df
    .groupby("cell_id")
    .agg(
        region=("region", "first"),
        avg_download_speed=("download_speed_mbps", "mean"),
        avg_latency_ms=("latency_ms", "mean"),
        avg_packet_loss=("packet_loss_pct", "mean"),
        avg_call_drop_rate=("call_drop_rate_pct", "mean"),
        avg_availability=("availability_pct", "mean")
    )
    .reset_index()
)

# Assign customers to network cells.
customer_cells = np.random.choice(
    cell_performance["cell_id"],
    size=NUMBER_OF_CUSTOMERS
)

customers_df = pd.DataFrame({
    "customer_id": [
        f"CUST{i:06d}"
        for i in range(1, NUMBER_OF_CUSTOMERS + 1)
    ],
    "cell_id": customer_cells
})

customers_df = customers_df.merge(
    cell_performance,
    on="cell_id",
    how="left"
)

# Customer segments.
customers_df["customer_segment"] = np.random.choice(
    ["Prepaid", "Postpaid", "Business"],
    size=NUMBER_OF_CUSTOMERS,
    p=[0.75, 0.20, 0.05]
)

# Customer data usage.
customers_df["data_usage_gb"] = np.round(
    np.random.lognormal(mean=1.2, sigma=0.8, size=NUMBER_OF_CUSTOMERS),
    2
)

# Introduce individual customer experience variation.
customers_df["avg_download_speed"] = np.round(
    customers_df["avg_download_speed"]
    * np.random.uniform(0.75, 1.15, NUMBER_OF_CUSTOMERS),
    2
)

customers_df["avg_latency_ms"] = np.round(
    customers_df["avg_latency_ms"]
    * np.random.uniform(0.85, 1.20, NUMBER_OF_CUSTOMERS),
    2
)

customers_df["failed_sessions"] = np.random.poisson(
    np.clip(
        customers_df["avg_latency_ms"] / 100
        + customers_df["avg_packet_loss"] * 0.8,
        0.1,
        10
    )
)

# Complaints increase with poor network experience.
complaint_probability = np.clip(
    0.05
    + (customers_df["avg_latency_ms"] / 300)
    + (customers_df["avg_packet_loss"] / 10),
    0.05,
    0.85
)

customers_df["complaints"] = np.random.binomial(
    n=4,
    p=complaint_probability
)

# --------------------------------------------------
# 4. CUSTOMER EXPERIENCE CLASSIFICATION
# --------------------------------------------------

customers_df["experience_score"] = np.select(
    [
        (
            (customers_df["avg_download_speed"] < 5)
            | (customers_df["avg_latency_ms"] > 150)
            | (customers_df["avg_packet_loss"] > 3)
        ),

        (
            (customers_df["avg_download_speed"] < 15)
            | (customers_df["avg_latency_ms"] > 80)
            | (customers_df["avg_packet_loss"] > 1)
        )
    ],
    [
        "Poor",
        "Fair"
    ],
    default="Good"
)

# Churn risk based on network experience and complaints.
churn_probability = np.clip(
    0.05
    + (customers_df["experience_score"] == "Poor") * 0.35
    + (customers_df["experience_score"] == "Fair") * 0.15
    + (customers_df["complaints"] >= 2) * 0.20
    + (customers_df["customer_segment"] == "Postpaid") * 0.05,
    0.02,
    0.90
)

customers_df["churn_risk"] = np.select(
    [
        churn_probability >= 0.50,
        churn_probability >= 0.25
    ],
    [
        "High",
        "Medium"
    ],
    default="Low"
)

# Remove intermediate analytical columns.
customers_df = customers_df.drop(
    columns=[
        "avg_packet_loss",
        "avg_call_drop_rate",
        "avg_availability",
        "experience_score",
        "experience_score" if "experience_score" in customers_df.columns else "customer_id"
    ],
    errors="ignore"
)

# Restore customer ID if it was accidentally selected.
# The intended customer dataset retains customer_id.

customers_df.to_csv(
    RAW_DIR / "customer_experience.csv",
    index=False
)

print("Customer experience dataset generated.")
print(f"Records: {len(customers_df):,}")

# --------------------------------------------------
# 5. GENERATION SUMMARY
# --------------------------------------------------

print("\n========== DATA GENERATION SUMMARY ==========")

print(f"Network records: {len(network_df):,}")
print(f"Customer records: {len(customers_df):,}")

print("\nCustomer segments:")
print(customers_df["customer_segment"].value_counts())

print("\nChurn risk distribution:")
print(customers_df["churn_risk"].value_counts())

print("\nNetwork regions:")
print(network_df["region"].nunique())

print("\nFiles saved in:", RAW_DIR)
