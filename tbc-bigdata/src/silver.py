"""LAYER SILVER: pembersihan, harmonisasi definisi WHO, model dimensi-fakta, dan audit kualitas data.

Tabel keluaran (Parquet):
  dim_country            1 baris per negara (nama, wilayah WHO, flag ASEAN)
  fact_notifications     negara x tahun  : notifikasi, konfirmasi lab, kaskade HIV, kaskade TBC-RR
  fact_notif_agesex      negara x tahun x jenis kelamin x usia (tabel panjang / tidy) - partisi per tahun
  fact_outcomes          negara x tahun x jenis kohort (new_relapse, rr_mdr, xdr, tbhiv)
  fact_burden            negara x tahun (1990-2013): estimasi insidensi, mortalitas, prevalensi, CDR
Laporan DQ (CSV): dq_report, dq_missingness, dq_missing_major_countries
"""
from __future__ import annotations

import logging

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from config import ASEAN_ISO3, BRONZE, SILVER, START_YEAR, TAB_DIR
from src.transforms import (
    agesex_long,
    confirmed_rr_tb,
    enrolled_rr_tb,
    to_double,
)

log = logging.getLogger("silver")

BURDEN_MAP = {
    "iso_3_character_country_territory_code": "iso3",
    "year": "year",
    "region": "region_in_burden_file",
    "estimated_total_population_number": "population",
    "estimated_incidence_all_forms_per_100_000_population": "incidence_per_100k",
    "estimated_number_of_incident_cases_all_forms": "incident_cases",
    "estimated_mortality_of_tb_cases_all_forms_excluding_hiv_per_100_000_population": "mortality_per_100k",
    "estimated_number_of_deaths_from_tb_all_forms_excluding_hiv": "deaths",
    "estimated_prevalence_of_tb_all_forms_per_100_000_population": "prevalence_per_100k",
    "estimated_hiv_in_incident_tb_percent": "hiv_in_incident_pct",
    "case_detection_rate_all_forms_percent": "cdr_pct",
}

NOTIF_NUMERIC = [
    "c_newinc", "new_labconf", "new_clindx", "new_ep", "newinc_rdx", "newrel_hivtest",
    "newrel_hivpos", "newrel_art", "conf_rrmdr", "conf_rr_nfqr", "conf_rr_fqr",
    "conf_rrmdr_tx", "conf_rr_nfqr_tx", "conf_rr_fqr_tx",
]
OUTCOME_GROUPS = {"new_relapse": "newrel", "rr_mdr": "mdr", "xdr": "xdr", "tbhiv": "tbhiv"}
OUTCOME_FIELDS = ["coh", "succ", "fail", "died", "lost"]


# ----------------------------------------------------------------------------- builders
def _col_or_null(df, name):
    return F.col(name) if name in df.columns else F.lit(None).cast("double")


def build_dim_country(notif):
    return (
        notif.filter(F.col("iso3").isNotNull())
        .groupBy("iso3")
        .agg(
            F.max_by("country", "year").alias("country"),
            F.max_by("iso2", "year").alias("iso2"),
            F.max_by("g_whoregion", "year").alias("who_region"),
        )
        .withColumn("is_asean", F.col("iso3").isin(ASEAN_ISO3))
    )


def build_fact_notifications(notif):
    n = to_double(notif, NOTIF_NUMERIC)
    return n.select(
        "iso3",
        F.col("year").try_cast("int").alias("year"),
        _col_or_null(n, "c_newinc").alias("notified_new_relapse"),
        _col_or_null(n, "new_labconf").alias("lab_confirmed_pulm_new"),
        _col_or_null(n, "new_clindx").alias("clin_diagnosed_pulm_new"),
        _col_or_null(n, "new_ep").alias("extrapulm_new"),
        _col_or_null(n, "newinc_rdx").alias("initial_test_rapid_dx"),
        _col_or_null(n, "newrel_hivtest").alias("hiv_tested"),
        _col_or_null(n, "newrel_hivpos").alias("hiv_positive"),
        _col_or_null(n, "newrel_art").alias("hiv_on_art"),
        confirmed_rr_tb().alias("rr_confirmed"),
        enrolled_rr_tb().alias("rr_enrolled"),
    )


def build_fact_agesex(notif):
    age_cols = [c for c in notif.columns if c.startswith("newrel_") and any(s in c for s in ("_m", "_f"))]
    n = to_double(notif.filter(F.col("year") >= START_YEAR), age_cols)
    return agesex_long(n, prefix="newrel").withColumn("year", F.col("year").try_cast("int"))


def build_fact_outcomes(outc):
    num = [f"{p}_{f}" for p in OUTCOME_GROUPS.values() for f in OUTCOME_FIELDS if f"{p}_{f}" in outc.columns]
    o = to_double(outc.filter(F.col("year") >= START_YEAR - 1), num)
    parts = []
    for cohort, prefix in OUTCOME_GROUPS.items():
        if f"{prefix}_coh" not in o.columns:
            continue
        parts.append(
            o.select(
                "iso3",
                F.col("year").try_cast("int").alias("year"),
                F.lit(cohort).alias("cohort"),
                *[_col_or_null(o, f"{prefix}_{f}").alias(f) for f in OUTCOME_FIELDS],
            )
        )
    long_df = parts[0]
    for p in parts[1:]:
        long_df = long_df.unionByName(p)
    return long_df.filter(F.col("coh").isNotNull() & (F.col("coh") > 0))


def build_fact_burden(burden):
    b = to_double(burden, [c for c in BURDEN_MAP if c not in ("iso_3_character_country_territory_code", "region")])
    return b.select(*[F.col(src).alias(dst) for src, dst in BURDEN_MAP.items()]).withColumn(
        "year", F.col("year").try_cast("int")
    )


# ----------------------------------------------------------------------------- audit DQ
def _dq(rows, check, table, n_rows, n_bad, severity, note):
    rows.append(
        {"check": check, "table": table, "n_rows": int(n_rows), "n_violations": int(n_bad),
         "pct": round(100 * n_bad / n_rows, 3) if n_rows else 0.0, "severity": severity, "note": note}
    )


def run_dq(dim, fn, fas, fo, fb, notif_bronze) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []

    # 1. duplikat kunci
    for name, df, keys in [
        ("fact_notifications", fn, ["iso3", "year"]),
        ("fact_outcomes", fo, ["iso3", "year", "cohort"]),
        ("fact_burden", fb, ["iso3", "year"]),
        ("fact_notif_agesex", fas, ["iso3", "year", "sex", "age_band"]),
    ]:
        total = df.count()
        dups = total - df.dropDuplicates(keys).count()
        _dq(rows, "duplikat kunci", name, total, dups, "error", f"kunci unik = {keys}")

    # 2. nilai negatif
    n_total = fn.count()
    neg = fn.filter(F.least(*[F.coalesce(F.col(c), F.lit(0.0)) for c in
                              ["notified_new_relapse", "lab_confirmed_pulm_new", "hiv_tested", "rr_confirmed"]]) < 0).count()
    _dq(rows, "nilai negatif", "fact_notifications", n_total, neg, "error", "jumlah kasus tidak boleh negatif")

    # 3. konsistensi kohort hasil pengobatan
    o_total = fo.count()
    comp_sum = sum(F.coalesce(F.col(c), F.lit(0.0)) for c in ["succ", "fail", "died", "lost"])
    _dq(rows, "sukses > kohort", "fact_outcomes", o_total, fo.filter(F.col("succ") > F.col("coh")).count(), "error",
        "jumlah sembuh+lengkap tidak boleh melebihi ukuran kohort")
    _dq(rows, "jumlah hasil > kohort", "fact_outcomes", o_total, fo.filter(comp_sum > F.col("coh")).count(), "error",
        "sukses+gagal+meninggal+putus > kohort = tidak mungkin")
    cohort_zero = notif_bronze.sparkSession.read.parquet(str(BRONZE / "outcomes")).filter(F.col("newrel_coh") == 0).count()
    _dq(rows, "kohort = 0 (dibuang)", "fact_outcomes", o_total, cohort_zero, "info", "baris tanpa kohort tidak dipakai")

    # 4. konsistensi kaskade HIV
    hv = fn.filter(F.col("hiv_tested").isNotNull() & (F.col("notified_new_relapse") > 0))
    _dq(rows, "HIV diuji > kasus dinotifikasi", "fact_notifications", hv.count(),
        hv.filter(F.col("hiv_tested") > F.col("notified_new_relapse")).count(), "warning",
        "rasio dibatasi maks. 100% di gold")
    hp = fn.filter(F.col("hiv_positive").isNotNull() & F.col("hiv_tested").isNotNull())
    _dq(rows, "HIV positif > diuji", "fact_notifications", hp.count(),
        hp.filter(F.col("hiv_positive") > F.col("hiv_tested")).count(), "error", "tidak mungkin")

    # 5. cakupan tabel usia-jenis kelamin terhadap total notifikasi (nilai tengah)
    cover = (
        fas.groupBy("iso3", "year").agg(F.sum("cases").alias("agesex_total"))
        .join(fn.select("iso3", "year", "notified_new_relapse"), ["iso3", "year"])
        .filter(F.col("notified_new_relapse") > 0)
        .withColumn("ratio", F.col("agesex_total") / F.col("notified_new_relapse"))
    )
    q = cover.approxQuantile("ratio", [0.1, 0.5, 0.9], 0.01)
    _dq(rows, "rasio kasus usia-sex / total notifikasi (P10|P50|P90)", "fact_notif_agesex", cover.count(),
        cover.filter((F.col("ratio") < 0.8) | (F.col("ratio") > 1.05)).count(), "warning",
        f"P10={q[0]:.2f} P50={q[1]:.2f} P90={q[2]:.2f}; di luar 80-105% = usia tak diketahui/tak dilaporkan")

    # 6. wilayah WHO berbeda antar vintage file
    mis = (
        fb.select("iso3", "region_in_burden_file").distinct()
        .join(dim.select("iso3", "who_region"), "iso3")
        .filter(F.col("region_in_burden_file") != F.col("who_region"))
    )
    mis_n = mis.count()
    mis_list = ", ".join(sorted(f"{r['iso3']} ({r['region_in_burden_file']}->{r['who_region']})" for r in mis.collect()))
    _dq(rows, "wilayah WHO beda antar-vintage (file estimasi vs notifikasi)", "dim_country", dim.count(), mis_n, "warning",
        f"negara: {mis_list[:200]}. Dipakai: wilayah dari file notifikasi (terbaru)")

    # 7. patahan definisi 2013 (new_sp -> newrel)
    legacy = notif_bronze.filter(F.col("year") < START_YEAR).filter(F.col("new_sp").isNotNull()).count() if "new_sp" in notif_bronze.columns else 0
    _dq(rows, "patahan definisi 2013 (new_sp -> newrel)", "bronze.notifications", notif_bronze.count(), legacy, "info",
        f"analisis memakai tahun >= {START_YEAR} agar definisi konsisten")

    dq_report = pd.DataFrame(rows)

    # 8. kelengkapan per tahun (jumlah negara yang melapor) untuk variabel kunci
    miss_cols = {
        "notified_new_relapse": fn, "lab_confirmed_pulm_new": fn, "hiv_tested": fn, "hiv_on_art": fn,
        "rr_confirmed": fn, "rr_enrolled": fn,
    }
    miss_parts = []
    for var, df in miss_cols.items():
        miss_parts.append(
            df.filter(F.col("year") >= START_YEAR).groupBy("year")
            .agg(F.count(F.when(F.col(var).isNotNull(), 1)).alias("n_countries_with_data"))
            .withColumn("variable", F.lit(var))
        )
    miss_parts.append(
        fo.filter(F.col("year") >= START_YEAR).groupBy("year", "cohort")
        .agg(F.count("*").alias("n_countries_with_data"))
        .withColumn("variable", F.concat(F.lit("outcome_cohort_"), F.col("cohort"))).drop("cohort")
    )
    miss = miss_parts[0]
    for p in miss_parts[1:]:
        miss = miss.unionByName(p)
    dq_miss = miss.toPandas().sort_values(["variable", "year"])

    # 9. negara beban tinggi yang TIDAK punya data pada tahun terbaru (bias agregat global)
    y_max = fn.agg(F.max("year")).first()[0]
    w = Window.orderBy(F.desc("notified_new_relapse"))
    top30 = (
        fn.filter(F.col("year") == y_max - 1).withColumn("rk", F.row_number().over(w)).filter("rk <= 30")
        .select("iso3", F.col("notified_new_relapse").alias(f"notified_{y_max - 1}"), "rk")
    )
    latest = fn.filter(F.col("year") == y_max).select("iso3", F.col("notified_new_relapse").alias(f"notified_{y_max}"))
    major = (
        top30.join(latest, "iso3", "left").join(dim.select("iso3", "country", "who_region"), "iso3")
        .filter(F.col(f"notified_{y_max}").isNull()).orderBy("rk")
    )
    dq_major = major.toPandas()
    _dq(rows, f"30 negara notifikasi terbesar ({y_max - 1}) tanpa data {y_max}", "fact_notifications", 30, len(dq_major),
        "warning", "total global tahun terbaru bisa under-estimate; lihat panel seimbang di gold")
    dq_report = pd.DataFrame(rows)
    return dq_report, dq_miss, dq_major


# ----------------------------------------------------------------------------- runner
def run(spark: SparkSession) -> None:
    notif = spark.read.parquet(str(BRONZE / "notifications")).filter(F.col("iso3").isNotNull() & F.col("year").isNotNull())
    outc = spark.read.parquet(str(BRONZE / "outcomes")).filter(F.col("iso3").isNotNull() & F.col("year").isNotNull())
    burd = spark.read.parquet(str(BRONZE / "burden")).filter(F.col("year").isNotNull())

    dim = build_dim_country(notif)
    fn = build_fact_notifications(notif)
    fas = build_fact_agesex(notif)
    fo_raw = build_fact_outcomes(outc)
    fb = build_fact_burden(burd)

    # audit SEBELUM pembersihan (supaya pelanggaran tercatat)
    dq_report, dq_miss, dq_major = run_dq(dim, fn, fas, fo_raw, fb, notif)

    # aturan pembersihan: buang kohort yang mustahil
    # NULL-safe: baris dengan hasil NULL tetap disimpan (ukuran kohort tetap informatif);
    # hanya baris yang TERBUKTI mustahil yang dibuang.
    comp_sum = sum(F.coalesce(F.col(c), F.lit(0.0)) for c in ["succ", "fail", "died", "lost"])
    impossible = F.coalesce(F.col("succ") > F.col("coh"), F.lit(False)) | (comp_sum > F.col("coh"))
    fo = fo_raw.filter(~impossible)

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    dq_report.to_csv(TAB_DIR / "dq_report.csv", index=False)
    dq_miss.to_csv(TAB_DIR / "dq_missingness.csv", index=False)
    dq_major.to_csv(TAB_DIR / "dq_missing_major_countries.csv", index=False)

    dim.write.mode("overwrite").parquet(str(SILVER / "dim_country"))
    fn.write.mode("overwrite").parquet(str(SILVER / "fact_notifications"))
    fas.write.mode("overwrite").partitionBy("year").parquet(str(SILVER / "fact_notif_agesex"))
    fo.write.mode("overwrite").parquet(str(SILVER / "fact_outcomes"))
    fb.write.mode("overwrite").parquet(str(SILVER / "fact_burden"))

    for name in ["dim_country", "fact_notifications", "fact_notif_agesex", "fact_outcomes", "fact_burden"]:
        log.info("silver.%s: %d baris", name, spark.read.parquet(str(SILVER / name)).count())
    log.info("DQ: %d pemeriksaan -> %s", len(dq_report), TAB_DIR / "dq_report.csv")
