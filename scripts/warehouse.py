"""Reconcile query-level results to the released model report using Spark SQL."""

import json
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession


def run(spark):
    report = json.loads(Path("docs/benchmark.json").read_bytes())
    base = Path("state/warehouse") / report["release"]
    for name, src, schema in [
        (
            "notices",
            "web/public/index/notices.json",
            "id string,date date,name string,text string,url string,photo string",
        ),
        (
            "audit",
            "docs/queries.json",
            "query string,expected string,predicted string,bm25 int,dense int,hybrid int",
        ),
    ]:
        spark.read.schema(schema).option("mode", "FAILFAST").option("multiLine", True).json(
            src
        ).createOrReplaceTempView(name)
    check = spark.sql("""SELECT count(*) n, count(distinct id) ids,
        count_if(date is null or date not between date '2022-01-01' and date '2026-11-30'
        or name is null or text is null or url is null) bad FROM notices""").first()
    test = report["test"]
    if check.n != check.ids or check.n != test["documents"] or check.bad:
        raise ValueError(f"Catalog contract violated: {check}")
    audit = spark.sql("""SELECT q.*, month(n.date) AS month,
        case when query rlike '[a-z][0-9]|[0-9][a-z]' then 'mixed_code' else 'plain' end as segment
        FROM audit q JOIN notices n ON n.id=q.expected AND year(n.date)=2026
        JOIN notices p ON p.id=q.predicted""")
    audit.createOrReplaceTempView("validated")
    if (
        spark.table("audit").count() != test["queries"]
        or audit.count() != test["queries"]
        or audit.select("query").distinct().count() != test["queries"]
    ):
        raise ValueError("Missing documents, duplicate queries or split leakage")
    if (
        audit.filter("query is null or (predicted=expected) != coalesce(hybrid=1,false)")
        .limit(1)
        .count()
    ):
        raise ValueError("Contradictory prediction")
    stats = ", ".join(
        f"count_if({m} <= {k})/count(*) as {m}_{k}"
        for m in ("bm25", "dense", "hybrid")
        for k in (1, 5)
    )
    metrics = spark.sql(f"SELECT {stats} FROM validated").first().asDict()
    for key, value in metrics.items():
        model, k = key.split("_")
        if abs(value - test[model]["r" + k]) > 1e-9:
            raise ValueError(key)

    def write(df, name, *parts):
        writer = df.write.mode("overwrite")
        if parts:
            writer = writer.partitionBy(*parts)
        writer.parquet(str(base / name))

    write(spark.sql("select *,year(date) AS year from notices"), "notices", "year")
    write(audit, "results", "month")
    write(
        spark.sql(
            f"SELECT month,segment,count(*) queries,{stats} FROM validated GROUP BY month,segment"
        ),
        "slices",
    )
    print("Reconciled", test["queries"], "queries", metrics, flush=True)


if __name__ == "__main__":
    os.environ.update(SPARK_LOCAL_IP="127.0.0.1", PYSPARK_PYTHON=sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("RecallLens")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    try:
        run(spark)
    finally:
        spark.stop()
