from pathlib import Path

from pyspark.sql import SparkSession

# 1. PROJECT CONFIGURATION

BASE_DIR = Path(__file__).resolve().parents[3]

RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "analytics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMER_FILE = RAW_DIR / "customer_experience.csv"


# 2. INITIALIZE SPARK via PySpark

spark = (
    SparkSession.builder
    .appName("CustomerExperienceAnalytics")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\nSpark customer analytics application started successfully.")

try:

    # 3. LOAD CUSTOMER DATA

    customers_df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(CUSTOMER_FILE))
    )

    print("\nCUSTOMER DATA")
    customers_df.show(5, truncate=False)

    print("\nCUSTOMER DATA SCHEMA")
    customers_df.printSchema()

    print("\nTOTAL CUSTOMERS' DATA")
    print(f"Total customers' data: {customers_df.count():,}")


    # 4. CREATE SPARK SQL VIEW

    customers_df.createOrReplaceTempView(
        "customer_experience"
    )

    print("\nCustomer experience SQL view created.")


    # 5. CUSTOMER EXPERIENCE BY REGION

    regional_analysis = spark.sql("""
        SELECT
            region,

            COUNT(*) AS total_customers,

            ROUND(AVG(avg_download_speed), 2)
                AS avg_download_speed,

            ROUND(AVG(avg_latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(failed_sessions), 2)
                AS avg_failed_sessions,

            SUM(complaints) AS total_complaints,

            ROUND(
                100.0 * SUM(
                    CASE
                        WHEN avg_download_speed < 10
                            OR avg_latency_ms > 80
                            OR failed_sessions >= 3
                        THEN 1
                        ELSE 0
                    END
                ) / COUNT(*),
                2
            ) AS poor_experience_pct

            FROM customer_experience

            GROUP BY region

            ORDER BY poor_experience_pct DESC
    """)

    print("\nCUSTOMER EXPERIENCE BY REGION")

    regional_analysis.show(20, truncate=False)


    # 6. CUSTOMER EXPERIENCE BY SEGMENT

    segment_analysis = spark.sql("""
        SELECT
            customer_segment,

            COUNT(*) AS total_customers,

            ROUND(AVG(data_usage_gb), 2)
                AS avg_data_usage_gb,

            ROUND(AVG(avg_download_speed), 2)
                AS avg_download_speed,

            ROUND(AVG(avg_latency_ms), 2)
                AS avg_latency,

            SUM(failed_sessions)
                AS total_failed_sessions,

            SUM(complaints)
                AS total_complaints,

            ROUND(AVG(
                CASE
                    WHEN avg_download_speed < 10
                      OR avg_latency_ms > 80
                      OR failed_sessions >= 3
                    THEN 1.0
                    ELSE 0.0
                END
            ) * 100, 2) AS poor_experience_pct

        FROM customer_experience

        GROUP BY customer_segment

        ORDER BY poor_experience_pct DESC
    """)

    print("\nCUSTOMER EXPERIENCE BY SEGMENT")

    segment_analysis.show(truncate=False)


    # 7. COMPLAINT ANALYSIS

    complaint_analysis = spark.sql("""
        SELECT
            complaints,

            COUNT(*) AS total_customers,

            ROUND(AVG(avg_download_speed), 2)
                AS avg_download_speed,

            ROUND(AVG(avg_latency_ms), 2)
                AS avg_latency,

            ROUND(AVG(failed_sessions), 2)
                AS avg_failed_sessions,

            ROUND(AVG(data_usage_gb), 2)
                AS avg_data_usage_gb

        FROM customer_experience

        GROUP BY complaints

        ORDER BY complaints
    """)

    print("\nCUSTOMER COMPLAINT ANALYSIS")

    complaint_analysis.show(truncate=False)


    # 8. IDENTIFY CUSTOMERS WITH POOR EXPERIENCE

    poor_experience_customers = spark.sql("""
        SELECT
            customer_id,
            region,
            cell_id,
            customer_segment,

            avg_download_speed,
            avg_latency_ms,

            failed_sessions,
            complaints,
            data_usage_gb,
            churn_risk,

            CASE
                WHEN avg_download_speed < 10
                  OR avg_latency_ms > 80
                  OR failed_sessions >= 3
                THEN 'Poor'

                WHEN avg_download_speed < 20
                  OR avg_latency_ms > 60
                  OR failed_sessions >= 1
                  OR complaints >= 1
                THEN 'Moderate'

                ELSE 'Good'
            END AS experience_category

        FROM customer_experience

        WHERE
            avg_download_speed < 10
            OR avg_latency_ms > 80
            OR failed_sessions >= 3

        ORDER BY
            complaints DESC,
            failed_sessions DESC,
            avg_download_speed ASC
    """)

    print("\nCUSTOMERS EXPERIENCING POOR NETWORK QUALITY")

    poor_experience_customers.show(20, truncate=False)


    # 9. CUSTOMER RETENTION PRIORITIES

    retention_priorities = spark.sql("""
        SELECT
            customer_id,
            region,
            cell_id,
            customer_segment,

            avg_download_speed,
            avg_latency_ms,

            failed_sessions,
            complaints,
            data_usage_gb,
            churn_risk,

            CASE
                WHEN customer_segment IN ('Postpaid', 'Business')
                 AND (
                     avg_download_speed < 10
                     OR avg_latency_ms > 80
                     OR failed_sessions >= 3
                     OR complaints >= 2
                 )
                THEN 'High'

                WHEN (
                    avg_download_speed < 10
                    OR avg_latency_ms > 80
                    OR failed_sessions >= 3
                    OR complaints >= 1
                )
                THEN 'Medium'

                ELSE 'Low'
            END AS retention_priority

        FROM customer_experience

        WHERE
            avg_download_speed < 10
            OR avg_latency_ms > 80
            OR failed_sessions >= 3
            OR complaints >= 1

        ORDER BY
            CASE
                WHEN customer_segment IN ('Postpaid', 'Business')
                 AND (
                     avg_download_speed < 10
                     OR avg_latency_ms > 80
                     OR failed_sessions >= 3
                     OR complaints >= 2
                 )
                THEN 1

                ELSE 2
            END,

            complaints DESC,
            failed_sessions DESC
    """)

    print("\nCUSTOMER RETENTION PRIORITIES")

    retention_priorities.show(20, truncate=False)


    # 10. IDENTIFY UPSELL OPPORTUNITIES

    upsell_opportunities = spark.sql("""
        SELECT
            customer_id,
            region,
            cell_id,
            customer_segment,

            data_usage_gb,

            avg_download_speed,
            avg_latency_ms,

            failed_sessions,
            complaints,

            'Potential Data Bundle Upsell'
                AS opportunity

        FROM customer_experience

        WHERE
            customer_segment IN ('Prepaid', 'Postpaid')

            AND data_usage_gb >= 10

            AND avg_download_speed >= 20
            AND avg_latency_ms <= 70

            AND failed_sessions <= 1
            AND complaints = 0

        ORDER BY data_usage_gb DESC
    """)

    print("\nPOTENTIAL DATA BUNDLE UPSELL OPPORTUNITIES")

    upsell_opportunities.show(20, truncate=False)

    # 11. EXPORT ANALYTICAL DATASETS

    results = {
        "customer_experience_by_region": regional_analysis,
        "customer_experience_by_segment": segment_analysis,
        "complaint_analysis": complaint_analysis,
        "poor_experience_customers": poor_experience_customers,
        "retention_priorities": retention_priorities,
        "upsell_opportunities": upsell_opportunities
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

finally:
    spark.stop()

    print("\nSpark session stopped.")
