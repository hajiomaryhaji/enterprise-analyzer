import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

network = pd.read_csv(
    BASE_DIR / "data/raw/network_performance.csv"
)

# 1. Average network performance by region
regional_analysis = (
    network.groupby("region")
    .agg(
        avg_download_speed=("download_speed_mbps", "mean"),
        avg_latency=("latency_ms", "mean"),
        avg_packet_loss=("packet_loss_pct", "mean"),
        avg_call_drop_rate=("call_drop_rate_pct", "mean")
    )
    .round(2)
    .reset_index()
)

print("\nREGIONAL NETWORK PERFORMANCE")
print(regional_analysis)


# 2. Identify poor-performing network sites
site_analysis = (
    network.groupby(["site_id", "region"])
    .agg(
        avg_download_speed=("download_speed_mbps", "mean"),
        avg_latency=("latency_ms", "mean"),
        avg_packet_loss=("packet_loss_pct", "mean")
    )
    .round(2)
    .reset_index()
)

worst_sites = site_analysis.sort_values(
    by="avg_download_speed",
    ascending=True
).head(10)

print("\n10 WORST-PERFORMING NETWORK SITES")
print(worst_sites)


# 3. Analyze performance by hour
network["timestamp"] = pd.to_datetime(network["timestamp"])

network["hour"] = network["timestamp"].dt.hour

hourly_analysis = (
    network.groupby("hour")
    .agg(
        avg_download_speed=("download_speed_mbps", "mean"),
        avg_latency=("latency_ms", "mean"),
        avg_active_users=("active_users", "mean")
    )
    .round(2)
    .reset_index()
)

print("\nHOURLY NETWORK PERFORMANCE")
print(hourly_analysis)


# 4. Identify congestion
congested_sites = site_analysis[
    (site_analysis["avg_download_speed"] < 10)
    & (site_analysis["avg_latency"] > 80)
]

print("\nPOTENTIALLY CONGESTED SITES")
print(congested_sites)
