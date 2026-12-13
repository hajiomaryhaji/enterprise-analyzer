from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    hour,
    to_timestamp
)

# 1. PROJECT CONFIGURATION

BASE_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "analytics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NETWORK_FILE = RAW_DIR / "network_performance.csv"

# 2. INITIALIZE SPARK via PySpark

spark = (
    SparkSession.builder
    .appName("NetworkExperienceAnalytics")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\nSpark network analytics application started successfully.")

try:

    # 3. LOAD NETWORK DATA

    network_df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(NETWORK_FILE))
    )

    print("\nNETWORK DATA")
    network_df.show(5, truncate=False)


    # 4. UNDERSTAND DATA STRUCTURE

    print("\nNETWORK DATA SCHEMA")
    network_df.printSchema()

    print("\nTOTAL NETWORK RECORDS")
    print(f"Total records: {network_df.count():,}")


    # 5. DATA PREPARATION

    network_df = (
        network_df
        .withColumn(
            "timestamp",
            to_timestamp(col("timestamp"))
        )
        .withColumn(
            "hour",
            hour(col("timestamp"))
        )
    )


    # 6. CREATE SPARK SQL VIEW

    network_df.createOrReplaceTempView(
        "network_performance"
    )

    print("\nSpark SQL temporary view created.")


    # 7. REGIONAL NETWORK PERFORMANCE

    regional_analysis = spark.sql("""
        SELECT
            region,

            ROUND(AVG(download_speed_mbps), 2)
                AS avg_download_speed,

            ROUND(AVG(latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(packet_loss_pct), 2)
                AS avg_packet_loss,

            ROUND(AVG(call_drop_rate_pct), 2)
                AS avg_call_drop_rate,

            ROUND(AVG(availability_pct), 2)
                AS avg_availability,

            ROUND(SUM(data_traffic_gb), 2)
                AS total_traffic_gb

            FROM network_performance

            GROUP BY region

            ORDER BY avg_download_speed ASC
    """)

    print("\nREGIONAL NETWORK PERFORMANCE")

    regional_analysis.show(10, truncate=False)


    # 8. WORST-PERFORMING NETWORK SITES

    site_analysis = spark.sql("""
        SELECT
            site_id,
            region,
            technology,

            ROUND(AVG(download_speed_mbps), 2)
                AS avg_download_speed,

            ROUND(AVG(latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(packet_loss_pct), 2)
                AS avg_packet_loss,

            ROUND(AVG(availability_pct), 2)
                AS avg_availability

            FROM network_performance

            GROUP BY site_id, region, technology

            ORDER BY avg_download_speed ASC
    """)

    print("\n 10 WORST-PERFORMING NETWORK SITES")
    site_analysis.show(10, truncate=False)


    # 9. HOURLY NETWORK PERFORMANCE

    hourly_analysis = spark.sql("""
        SELECT
            hour,

            ROUND(AVG(download_speed_mbps), 2)
                AS avg_download_speed,

            ROUND(AVG(latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(packet_loss_pct), 2)
                AS avg_packet_loss

            FROM network_performance

            GROUP BY hour

            ORDER BY hour
    """)

    print("\nHOURLY NETWORK PERFORMANCE")
    hourly_analysis.show(24, truncate=False)


    # 10. POTENTIALLY CONGESTED NETWORK SITES

    congested_sites = spark.sql("""
        SELECT
            site_id,
            region,
            technology,

            ROUND(AVG(download_speed_mbps), 2)
                AS avg_download_speed,

            ROUND(AVG(latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(active_users), 2)
                AS avg_active_users,

            ROUND(AVG(packet_loss_pct), 2)
                AS avg_packet_loss

            FROM network_performance

            GROUP BY site_id, region, technology

            HAVING AVG(download_speed_mbps) < 10 AND AVG(latency_ms) > 80

            ORDER BY avg_download_speed ASC
    """)

    print("\nPOTENTIALLY CONGESTED NETWORK SITES")
    congested_sites.show(20, truncate=False)


    # 11. EXPORT ANALYTICAL RESULTS

    results = {
        "regional_performance": regional_analysis,
        "worst_sites": site_analysis,
        "hourly_performance": hourly_analysis,
        "congested_sites": congested_sites
    }

    for name, dataframe in results.items():
        output_path = OUTPUT_DIR / name

        (
            dataframe
            .coalesce(1)
            .write
            .mode("overwrite")
            .option("header", True)
            .csv(str(output_path))
        )

        print(f"Exported: {output_path}")

    print("\nNETWORK ANALYTICS COMPLETED SUCCESSFULLY.")

finally:
    spark.stop()

    print("\nSpark session stopped.")
