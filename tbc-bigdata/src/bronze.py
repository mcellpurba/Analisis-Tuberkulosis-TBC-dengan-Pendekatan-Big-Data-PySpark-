"""LAYER BRONZE: ingest CSV mentah -> Parquet (tanpa mengubah isi, hanya sanitasi nama kolom + metadata).

Prinsip: bronze = salinan setia sumber. Perbaikan/kebersihan dilakukan di silver.
"""
from __future__ import annotations

import logging

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config import BRONZE, DATA_RAW, REQUIRED_COLUMNS, SOURCES
from src.transforms import sanitize_columns

log = logging.getLogger("bronze")


def ingest_table(spark: SparkSession, name: str) -> int:
    path = DATA_RAW / SOURCES[name]["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} tidak ada. Jalankan dulu: python -m src.download_data")

    df = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .option("nullValue", "NA")
        .csv(str(path))
    )
    df = sanitize_columns(df)

    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{name}] kolom wajib hilang: {missing}. Skema sumber berubah? "
            "Periksa data dictionary WHO: https://extranet.who.int/tme/generateCSV.asp?ds=dictionary"
        )

    df = df.withColumn("_source_file", F.lit(path.name)).withColumn("_ingested_at", F.current_timestamp())
    out = BRONZE / name
    df.write.mode("overwrite").parquet(str(out))
    n = spark.read.parquet(str(out)).count()
    log.info("bronze.%s: %d baris, %d kolom -> %s", name, n, len(df.columns), out)
    return n


def run(spark: SparkSession) -> dict[str, int]:
    return {name: ingest_table(spark, name) for name in SOURCES}
