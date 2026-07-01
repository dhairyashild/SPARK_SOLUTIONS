# ===================================================================
# PYSPARK INTERVIEW MASTERY - PRODUCTION GRADE CHEAT SHEET
# ===================================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.sql.window import Window

spark = SparkSession.builder.appName("PySpark_Interview_Mastery") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .getOrCreate()

# ===================================================================
# LEVEL 1: CRITICAL (MUST KNOW - ASKED IN 90% INTERVIEWS)
# ===================================================================

# 1. FLATTEN NESTED COLUMNS (02:49) - DAILY USE
df_flat = df_nested.select(
    "id", 
    "name", 
    col("address.city").alias("city"), 
    col("address.zip").alias("zip")
)

# 2. WINDOW FUNCTION RANKING (47:16) - MOST IMPORTANT
window_spec = Window.partitionBy("dept").orderBy(col("salary").desc())
df_ranked = df.withColumn("rank", rank().over(window_spec)) \
              .withColumn("row_num", row_number().over(window_spec)) \
              .withColumn("dense_rank", dense_rank().over(window_spec))
# WHY: row_number() for unique ranking, rank() for gaps, dense_rank() for no gaps
# Nth Highest Salary: df_ranked.filter(col("rank")==N)
# Second Highest by Dept: df_ranked.filter(col("rank")==2)

# 3. GROUP BY & AGGREGATIONS (06:56, 04:48) - DAILY USE
df_grouped = df.groupBy("city", "gender").agg(
    count("*").alias("total"),
    sum("salary").alias("total_salary"),
    avg("age").alias("avg_age"),
    max("salary").alias("max_salary"),
    min("salary").alias("min_salary"),
    collect_list("name").alias("employees")  # Useful for array aggregation
)

# 4. DEDUPLICATE RECORDS (01:12:26, 06:01:41)
# Method 1: dropDuplicates (Fastest for simple dedup)
df_dedup = df.dropDuplicates(["id"])
# Method 2: row_number() - Use when you need specific record (latest timestamp)
window_spec = Window.partitionBy("id").orderBy(col("timestamp").desc())
df_dedup_adv = df.withColumn("row_num", row_number().over(window_spec)) \
                 .filter(col("row_num") == 1) \
                 .drop("row_num")
# Method 3: Keep lowest marks (03:23:48)
df_lowest_marks = df.groupBy("id").agg(min("marks").alias("marks"))

# 5. HANDLE MISSING VALUES (04:18:15)
# Replace nulls with specific values
df_filled = df.fillna({
    "salary": 0, 
    "age": df.select(mean("age")).collect()[0][0],  # Mean imputation
    "city": "Unknown",
    "status": "Active"
})
# Drop rows with null in critical columns
df_dropped = df.dropna(subset=["id", "name", "email"])
# Replace empty strings with null for consistency
df_cleaned = df.withColumn("name", when(trim(col("name")) == "", None).otherwise(col("name")))

# 6. SPLIT & EXPLODE (19:14, 55:36, 03:58:57)
df_split = df.withColumn("items_array", split(col("items"), ","))
df_exploded = df_split.withColumn("item", explode(col("items_array")))
# Word Count: Standard interview question
df_word_count = df_exploded.groupBy("item").agg(count("*").alias("word_count")) \
                           .orderBy(col("word_count").desc())

# 7. FILTER ODD IDs & CONDITIONAL EXCLUSION (33:15, 01:33:25)
df_filtered = df.filter((col("id") % 2 == 1) & (col("status") != "inactive"))
df_excluded = df.filter(~col("status").isin(["cancelled", "refunded", "deleted"]))
# Using SQL expression for complex conditions
df_filtered_sql = df.filter("id % 2 = 1 AND status NOT IN ('inactive', 'deleted')")

# 8. NULL COUNT ANALYSIS (59:44, 04:15:56)
null_counts = df.select([count(when(col(c).isNull(), c)).alias(c) for c in df.columns])
null_counts.show()  # Get null count per column
df_not_null = df.filter(col("email").isNotNull() & col("phone").isNotNull())

# ===================================================================
# LEVEL 2: IMPORTANT (ASKED IN 70% INTERVIEWS)
# ===================================================================

# 9. Nth HIGHEST SALARY (01:36:09, 03:29:13)
# By Department
window_spec = Window.partitionBy("dept").orderBy(col("salary").desc())
df_nth_dept = df.withColumn("rank", dense_rank().over(window_spec)) \
                .filter(col("rank") == N) \
                .drop("rank")
# Global (All employees)
window_spec = Window.orderBy(col("salary").desc())
df_nth_global = df.withColumn("rank", dense_rank().over(window_spec)) \
                  .filter(col("rank") == N)

# 10. TOP-N PRODUCTS / REVENUE (36:43, 02:20:18)
window_spec = Window.partitionBy("category").orderBy(col("revenue").desc())
df_top_n = df.withColumn("rank", rank().over(window_spec)) \
             .filter(col("rank") <= 5) \
             .drop("rank")

# 11. SPLIT COLUMN INTO MULTIPLE COLUMNS (19:14, 04:55:27)
# Split full name into first and last
df_splitted = df.withColumn("first_name", split(col("full_name"), " ")[0]) \
                .withColumn("last_name", split(col("full_name"), " ")[1])
# Split marks into subject columns (3 subjects: math, science, english)
df_subjects = df.withColumn("math", split(col("marks"), ",")[0]) \
                .withColumn("science", split(col("marks"), ",")[1]) \
                .withColumn("english", split(col("marks"), ",")[2])

# 12. STRING PATTERN MATCHING (01:31:04, 04:31:14)
# Credit card masking
df_masked = df.withColumn("masked_cc", 
    regexp_replace(col("credit_card"), r"\d{4}(?=\d{4}$)", "XXXX"))
# Extract pincode from address (6 digits)
df_pincode = df.withColumn("pincode", regexp_extract(col("address"), r"\b\d{6}\b", 0))
# Extract email domain
df_domain = df.withColumn("domain", regexp_extract(col("email"), r"@([a-zA-Z0-9.-]+)", 1))

# 13. UNION DIFFERENT SCHEMAS (01:18:22)
df_union = df1.unionByName(df2, allowMissingColumns=True)  # Handles missing columns
df_union_filled = df1.unionByName(
    df2.fillna({"missing_col": "NA"}), 
    allowMissingColumns=True
)  # Fill missing before union

# 14. LAG/LEAD ANALYSIS (02:45:36, 06:38:40)
window_spec = Window.partitionBy("product").orderBy("date")
df_lag = df.withColumn("prev_revenue", lag("revenue", 1).over(window_spec)) \
           .withColumn("next_revenue", lead("revenue", 1).over(window_spec))
df_growth = df_lag.withColumn("growth", 
    (col("revenue") - col("prev_revenue")) / col("prev_revenue") * 100)

# 15. CALCULATE PERCENTAGE & GRADE (01:23:34)
df_with_percent = df.withColumn("percent", col("marks") / col("total_marks") * 100)
df_with_grade = df.withColumn("grade", 
    when(col("percent") >= 90, "A+")
    .when(col("percent") >= 80, "A")
    .when(col("percent") >= 70, "B")
    .when(col("percent") >= 60, "C")
    .when(col("percent") >= 50, "D")
    .otherwise("F"))

# 16. DATA CLEANSING & IMPUTATION (41:12, 04:26:16)
df_clean = df.withColumn("phone", regexp_replace(col("phone"), "[^0-9]", "")) \
             .withColumn("email", lower(trim(col("email")))) \
             .withColumn("name", initcap(trim(col("name")))) \
             .withColumn("date", to_date(col("date"), "yyyy-MM-dd"))
# Remove records with invalid format
df_valid = df_clean.filter(
    col("email").rlike("^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$") &
    col("phone").rlike("^[0-9]{10}$")
)

# 17. BROADCAST JOIN OPTIMIZATION (INTERVIEW CRITICAL)
from pyspark.sql.functions import broadcast
df_joined = df_large.join(broadcast(df_small), on="id", how="left")
# WHY: For small dimension tables, broadcast join avoids shuffling
# Check table size: df_small.count() < 10M AND df_small.rdd.getNumPartitions() < 10

# ===================================================================
# LEVEL 3: GOOD TO KNOW (ASKED IN 50% INTERVIEWS)
# ===================================================================

# 18. CITY-WISE GENDER ANALYSIS (04:48:14)
df_city_gender = df.groupBy("city", "gender").agg(
    count("*").alias("count"),
    avg("salary").alias("avg_salary"),
    sum("salary").alias("total_salary"),
    max("salary").alias("max_salary"),
    min("salary").alias("min_salary")
).orderBy("city", col("count").desc())

# 19. MONTHLY CUMULATIVE REVENUE (22:49, 04:58:05)
df_monthly = df.withColumn("month", date_format(col("order_date"), "yyyy-MM")) \
               .groupBy("month").agg(sum("revenue").alias("monthly_revenue"))
# Cumulative window
window_spec = Window.orderBy("month").rowsBetween(Window.unboundedPreceding, Window.currentRow)
df_cumulative = df_monthly.withColumn("cumulative_revenue", 
    sum("monthly_revenue").over(window_spec))

# 20. PIVOT (03:56:14)
df_pivot = df.groupBy("year").pivot("category").agg(sum("quantity"))
# Fill nulls after pivot
df_pivot_filled = df_pivot.fillna(0)

# 21. JOIN WITH NULL FILTERING (03:12:55)
# Find records in left that don't exist in right
df_left_only = df_left.join(df_right, on="id", how="left_anti")
# Or using left join with null filter
df_left_only_alt = df_left.join(df_right, on="id", how="left") \
                          .filter(col("right_col").isNull())

# 22. HIGH-FREQUENCY CUSTOMER PERCENTAGE (03:06:03)
df_freq = df.groupBy("customer_id").agg(count("*").alias("order_count"))
total_customers = df_freq.count()
high_freq = df_freq.filter(col("order_count") >= 10).count()
high_freq_percent = (high_freq / total_customers) * 100
print(f"High Frequency Customers: {high_freq_percent:.2f}%")

# 23. CONSECUTIVE ANALYSIS (06:44:12)
df_monthly = df.withColumn("month", date_format(col("order_date"), "yyyy-MM"))
window_spec = Window.partitionBy("customer_id").orderBy("month")
df_consecutive = df_monthly.withColumn("prev_month", lag("month", 1).over(window_spec))
df_consecutive = df_consecutive.withColumn("is_consecutive", 
    when(months_between(
        to_date(concat(col("month"), "-01"), "yyyy-MM-dd"),
        to_date(concat(col("prev_month"), "-01"), "yyyy-MM-dd")
    ) == 1, 1).otherwise(0))

# 24. SPLIT & COUNT VALUES (04:12:54)
df_exploded = df.withColumn("item", explode(split(col("items"), ",")))
df_count = df_exploded.groupBy("item").agg(count("*").alias("frequency")) \
                      .orderBy(col("frequency").desc())

# 25. TOP/BOTTOM N PER GROUP (06:09:30)
window_spec_top = Window.partitionBy("dept").orderBy(col("salary").desc())
window_spec_bottom = Window.partitionBy("dept").orderBy(col("salary").asc())
df_top_bottom = df.withColumn("top_rank", rank().over(window_spec_top)) \
                  .withColumn("bottom_rank", rank().over(window_spec_bottom))
df_extreme = df_top_bottom.filter((col("top_rank") <= 3) | (col("bottom_rank") <= 3))

# ===================================================================
# LEVEL 4: ADVANCED (ASKED IN 30% INTERVIEWS)
# ===================================================================

# 26. MANAGERIAL HIERARCHY ANALYSIS (02:03:49)
# Using self-join to get manager information
df_hierarchy = df.alias("e") \
    .join(df.alias("m"), col("e.manager_id") == col("m.emp_id"), "left") \
    .select(
        col("e.emp_id"),
        col("e.name").alias("employee"),
        col("m.name").alias("manager"),
        col("e.level")
    )
# For multi-level hierarchy, use iterative joins or Spark GraphFrames

# 27. SOURCE TARGET DATA VALIDATION (02:08:22)
# Find mismatches between source and target
df_diff = df_source.join(df_target, on="id", how="full_outer") \
    .filter(
        (col("source_col").isNull()) | 
        (col("target_col").isNull()) | 
        (col("source_col") != col("target_col"))
    )
# Count mismatches
mismatch_count = df_diff.count()
print(f"Data Mismatches: {mismatch_count}")

# 28. CROSS JOIN WITH CARE (OPTIMIZATION)
# Use broadcast hint for small dimension tables
df_cross = df_large.crossJoin(broadcast(df_small))  # Only if dimension table is small

# 29. PARETO ANALYSIS (07:04:54)
df_pareto = df.groupBy("product").agg(sum("sales").alias("total_sales")) \
    .withColumn("sales_percent", col("total_sales") / sum("total_sales").over(Window.partitionBy()) * 100) \
    .withColumn("cumulative_percent", sum("sales_percent").over(Window.orderBy(col("sales_percent").desc())))
# Products contributing to 80% of sales
df_pareto_80 = df_pareto.filter(col("cumulative_percent") <= 80)

# 30. LEAGUE STANDINGS (06:49:59)
df_points = df.withColumn("points", 
    when(col("result") == "Win", 3)
    .when(col("result") == "Draw", 1)
    .otherwise(0))
df_standings = df_points.groupBy("team").agg(
    sum("points").alias("total_points"),
    count(when(col("result") == "Win", 1)).alias("wins"),
    count(when(col("result") == "Draw", 1)).alias("draws"),
    count(when(col("result") == "Loss", 1)).alias("losses")
).withColumn("rank", dense_rank().over(Window.orderBy(col("total_points").desc())))

# 31. YEAR-OVER-YEAR GROWTH (05:15:02)
df_yoy = df.withColumn("year", year(col("order_date"))) \
    .groupBy("year").agg(sum("sales").alias("total_sales"))
window_spec = Window.orderBy("year")
df_yoy = df_yoy.withColumn("prev_year_sales", lag("total_sales", 1).over(window_spec))
df_yoy = df_yoy.withColumn("yoy_growth_percent", 
    (col("total_sales") - col("prev_year_sales")) / col("prev_year_sales") * 100)

# 32. PRODUCT PERFORMANCE CLASSIFICATION (02:14:16)
df_performance = df.groupBy("product").agg(avg("sales").alias("avg_sales"))
mean_sales = df_performance.select(mean("avg_sales")).collect()[0][0]
std_sales = df_performance.select(stddev("avg_sales")).collect()[0][0]
df_classified = df_performance.withColumn("performance",
    when(col("avg_sales") > mean_sales + std_sales, "Outstanding")
    .when(col("avg_sales") > mean_sales, "Good")
    .when(col("avg_sales") > mean_sales - std_sales, "Average")
    .otherwise("Poor"))

# 33. RUNNING BALANCE ANALYSIS (05:45:53)
window_spec = Window.orderBy("transaction_date").rowsBetween(
    Window.unboundedPreceding, 
    Window.currentRow
)
df_balance = df.withColumn("running_balance", 
    sum(col("amount")).over(window_spec))
df_negative = df_balance.filter(col("running_balance") < 0)

# 34. BAD DATA RECORDS DETECTION (04:42:08)
df_bad = df.filter(
    (col("id").isNull()) | 
    (col("email").rlike("^[a-zA-Z0-9]+@[a-zA-Z]+\\.[a-zA-Z]{2,}$") == False) |
    (col("phone").rlike("^[0-9]{10}$") == False) |
    (col("date").rlike("^\\d{4}-\\d{2}-\\d{2}$") == False) |
    (col("salary") < 0)
)

# 35. CONSECUTIVE SEAT SWAP (01:03:32)
df_swapped = df.withColumn("seat_id", 
    when(col("id") % 2 == 1, 
         when(lag("id", 1).over(Window.orderBy("id")).isNull(), col("id"))
         .otherwise(lag("id", 1).over(Window.orderBy("id"))))
    .otherwise(lead("id", 1).over(Window.orderBy("id"))))

# ===================================================================
# PERFORMANCE OPTIMIZATION PATTERNS (INTERVIEW CRITICAL)
# ===================================================================

# 1. Broadcast Join for Small Tables
df_optimized = df_large.join(broadcast(df_small), on="key", how="left")

# 2. Partition Pruning
df_filtered = df.filter(col("date") >= "2024-01-01")  # Always filter before join

# 3. Column Pruning
df_selected = df.select("id", "name", "salary")  # Select only needed columns

# 4. Use Cache Strategically
df_cached = df.filter(col("status") == "active").cache()

# 5. Avoid UDFs When Possible
# Bad: udf(lambda x: x.upper())
# Good: upper(col("name"))

# 6. Re-partition for Skew
df_repartitioned = df.repartition(200, "key")

# 7. Use Broadcast for Small Lookups
lookup_map = {1: "A", 2: "B", 3: "C"}
broadcast_map = spark.sparkContext.broadcast(lookup_map)

# ===================================================================
# TOP 10 INTERVIEW QUESTIONS WITH ANSWERS
# ===================================================================

# Q1: Flatten nested JSON
# A1: df.select("*", col("address.city").alias("city"))

# Q2: Find Nth highest salary by department
# A2: Window partition + dense_rank

# Q3: Remove duplicates keeping latest record
# A3: row_number() over Window partitioned by key order by timestamp desc

# Q4: Split and explode comma-separated values
# A4: explode(split(col("values"), ","))

# Q5: Calculate running total
# A5: sum(col).over(Window.orderBy("date"))

# Q6: Top 5 products by revenue per category
# A6: rank() over(Window.partitionBy("category").orderBy("revenue").desc())

# Q7: Percentage of customers with > 10 orders
# A7: Group by customer, count, filter, calculate percent

# Q8: Year-over-year sales growth
# A8: lag function with Window

# Q9: Fill missing values with mean
# A9: fillna({"col": mean_value})

# Q10: Union DataFrames with different schemas
# A10: unionByName(allowMissingColumns=True)

# ===================================================================
# SPARK CONFIGURATION TIPS (IMPRESS INTERVIEWERS)
# ===================================================================

# For large shuffles
spark.conf.set("spark.sql.shuffle.partitions", "200")
# For adaptive query execution (Spark 3.0+)
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
# For broadcast threshold (default 10MB)
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "104857600")  # 100MB

# ===================================================================
# END OF PRODUCTION GRADE CHEAT SHEET
# ===================================================================
