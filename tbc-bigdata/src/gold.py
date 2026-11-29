"""LAYER GOLD: tabel analitik siap pakai (agregasi, window function, Spark SQL).

Pertanyaan analisis (RQ):
  RQ1  Bagaimana tren notifikasi TBC global/regional & seberapa cepat pulih dari COVID-19?
  RQ2  Di mana posisi Indonesia (peringkat, pangsa, dibanding ASEAN)?
  RQ3  Siapa yang terdampak (usia & jenis kelamin)?
  RQ4  Seberapa baik hasil pengobatan, dan apakah rata-rata sederhana menyesatkan?
  RQ5  Kaskade TBC resistan obat (RR/MDR): terdiagnosis vs diobati.
  RQ6  Kaskade TB-HIV & kualitas diagnosis (konfirmasi bakteriologis).
  RQ7  Seberapa besar kesenjangan deteksi (estimasi vs terlapor) & tren jangka panjang 1990-2013?
"""
from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import (
    ASEAN_ISO3, BASELINE_YEAR, FOCUS_ISO3, GOLD, SILVER, START_YEAR, TAB_DIR,
)
from src.transforms import safe_ratio

log = logging.getLogger("gold")


# ------------------------------------------------------------------------ helper
def _load(spark: SparkSession, name: str) -> DataFrame:
    return spark.read.parquet(str(SILVER / name))


def _save(spark: SparkSession, df: DataFrame, name: str) -> None:
    out = GOLD / name
    df.write.mode("overwrite").parquet(str(out))
    pdf = spark.read.parquet(str(out)).toPandas()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    pdf.to_csv(TAB_DIR / f"{name}.csv", index=False)
    log.info("gold.%-28s %5d baris", name, len(pdf))


def _scoped(df: DataFrame, agg_fn, keys: tuple[str, ...] = ("year",)) -> DataFrame:
    """Jalankan agregasi yang sama untuk 3 cakupan: tiap wilayah WHO, GLOBAL, dan negara fokus."""
    by_region = agg_fn(df.groupBy("who_region", *keys)).withColumnRenamed("who_region", "scope")
    glob = agg_fn(df.groupBy(*keys)).withColumn("scope", F.lit("GLOBAL"))
    focus = agg_fn(df.filter(F.col("iso3") == FOCUS_ISO3).groupBy(*keys)).withColumn("scope", F.lit(FOCUS_ISO3))
    return by_region.unionByName(glob).unionByName(focus)


def _notif_enriched(spark: SparkSession) -> DataFrame:
    return _load(spark, "fact_notifications").join(_load(spark, "dim_country"), "iso3")


# ------------------------------------------------------------------------ RQ1
def rq1_trend(spark: SparkSession) -> None:
    base = _notif_enriched(spark).filter(
        (F.col("year") >= START_YEAR) & F.col("notified_new_relapse").isNotNull()
    )
    y_max = base.agg(F.max("year")).first()[0]
    n_years = y_max - START_YEAR + 1

    # Panel seimbang: hanya negara yang melapor di SEMUA tahun -> tren tidak bias oleh perubahan jumlah pelapor
    panel = base.groupBy("iso3").agg(F.countDistinct("year").alias("ny")).filter(F.col("ny") == n_years).select("iso3")

    def trend(df: DataFrame, label: str) -> DataFrame:
        agg = lambda g: g.agg(  # noqa: E731
            F.sum("notified_new_relapse").alias("notified"), F.countDistinct("iso3").alias("n_countries")
        )
        t = agg(df.groupBy("who_region", "year")).unionByName(agg(df.groupBy("year")).withColumn("who_region", F.lit("GLOBAL")))
        w = Window.partitionBy("who_region").orderBy("year")
        base_val = F.max(F.when(F.col("year") == BASELINE_YEAR, F.col("notified"))).over(Window.partitionBy("who_region"))
        return (
            t.withColumn("yoy_pct", (safe_ratio("notified", F.lag("notified").over(w)) - 1) * 100)
            .withColumn("index_base", safe_ratio("notified", base_val) * 100)
            .withColumn("panel", F.lit(label))
        )

    out = trend(base, "as_reported").unionByName(trend(base.join(panel, "iso3"), "balanced_panel"))
    _save(spark, out.orderBy("panel", "who_region", "year"), "rq1_trend_region_year")
    _save(spark, panel.join(_load(spark, "dim_country"), "iso3").select("iso3", "country", "who_region"), "rq1_balanced_panel_members")


# ------------------------------------------------------------------------ RQ2
def rq2_position(spark: SparkSession) -> None:
    n = _notif_enriched(spark).filter(F.col("year") >= START_YEAR)
    n.createOrReplaceTempView("notif_enriched")
    y_max = n.filter(F.col("notified_new_relapse").isNotNull()).agg(F.max("year")).first()[0]

    # Spark SQL: peringkat + pangsa + pangsa kumulatif pada tahun terbaru
    top = spark.sql(
        f"""
        WITH latest AS (
            SELECT iso3, country, who_region, notified_new_relapse AS notified
            FROM notif_enriched WHERE year = {y_max} AND notified_new_relapse IS NOT NULL
        )
        SELECT {y_max} AS year,
               RANK() OVER (ORDER BY notified DESC)                                   AS rank,
               country, iso3, who_region, notified,
               ROUND(100 * notified / SUM(notified) OVER (), 2)                       AS share_pct,
               ROUND(100 * SUM(notified) OVER (ORDER BY notified DESC
                      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                     / SUM(notified) OVER (), 2)                                      AS cum_share_pct
        FROM latest ORDER BY rank
        """
    )
    _save(spark, top, "rq2_top_countries_latest")

    # Peringkat & pangsa Indonesia tiap tahun (window function)
    w_year = Window.partitionBy("year")
    ranked = (
        n.filter(F.col("notified_new_relapse").isNotNull())
        .withColumn("rank", F.rank().over(w_year.orderBy(F.desc("notified_new_relapse"))))
        .withColumn("year_total", F.sum("notified_new_relapse").over(w_year))
        .withColumn("n_countries", F.count("*").over(w_year))
        .filter(F.col("iso3") == FOCUS_ISO3)
        .select("year", "rank", F.col("notified_new_relapse").alias("notified"),
                F.round(safe_ratio("notified_new_relapse", "year_total") * 100, 2).alias("share_pct"), "n_countries")
        .orderBy("year")
    )
    _save(spark, ranked, "rq2_focus_rank_by_year")

    # Perbandingan ASEAN, indeks 2019 = 100
    asean = n.filter(F.col("iso3").isin(ASEAN_ISO3) & F.col("notified_new_relapse").isNotNull())
    w = Window.partitionBy("iso3")
    base_val = F.max(F.when(F.col("year") == BASELINE_YEAR, F.col("notified_new_relapse"))).over(w)
    asean = asean.select(
        "year", "iso3", "country", F.col("notified_new_relapse").alias("notified"),
        (safe_ratio("notified_new_relapse", base_val) * 100).alias("index_base"),
    ).orderBy("iso3", "year")
    _save(spark, asean, "rq2_asean_year")


# ------------------------------------------------------------------------ RQ3
def rq3_demography(spark: SparkSession) -> None:
    fas = _load(spark, "fact_notif_agesex").join(_load(spark, "dim_country"), "iso3")
    y_max = fas.agg(F.max("year")).first()[0]

    # Piramida kasus negara fokus, tahun terbaru
    foc = fas.filter((F.col("iso3") == FOCUS_ISO3) & (F.col("year") == y_max))
    tot = foc.agg(F.sum("cases")).first()[0]
    _save(spark, foc.select("year", "sex", "age_band", "cases",
                            F.round(F.col("cases") / F.lit(tot) * 100, 2).alias("pct_of_total")).orderBy("sex", "age_band"),
          "rq3_age_sex_focus_latest")

    # Indikator demografis per negara-tahun
    def share(cond):
        return F.sum(F.when(cond, F.col("cases")))

    ctry = fas.groupBy("iso3", "country", "who_region", "year").agg(
        F.sum("cases").alias("total"),
        share(F.col("age_band") == "0-14").alias("child"),
        share((F.col("sex") == "M") & (F.col("age_band") != "0-14")).alias("male15"),
        share((F.col("sex") == "F") & (F.col("age_band") != "0-14")).alias("female15"),
        share(F.col("age_band").isin("45-54", "55-64", "65+")).alias("age45plus"),
    ).select(
        "iso3", "country", "who_region", "year", "total",
        (safe_ratio("child", "total") * 100).alias("child_share_pct"),
        (safe_ratio("male15", F.col("male15") + F.col("female15")) * 100).alias("male_share_15plus_pct"),
        safe_ratio("male15", "female15").alias("mf_ratio_15plus"),
        (safe_ratio("age45plus", "total") * 100).alias("age45plus_share_pct"),
    )
    _save(spark, ctry.filter(F.col("total") >= 50).orderBy("iso3", "year"), "rq3_demography_country_year")

    # Posisi negara fokus relatif terhadap sebaran negara lain (persentil)
    latest = ctry.filter((F.col("year") == y_max) & (F.col("total") >= 200))
    metrics = ["child_share_pct", "male_share_15plus_pct", "mf_ratio_15plus", "age45plus_share_pct"]
    rows = []
    for m in metrics:
        med, p25, p75 = latest.approxQuantile(m, [0.5, 0.25, 0.75], 0.001)
        f_val = latest.filter(F.col("iso3") == FOCUS_ISO3).select(m).first()[0]
        pct_rank = latest.filter(F.col(m) <= f_val).count() / latest.count() * 100
        rows.append((m, y_max, f_val, med, p25, p75, pct_rank, latest.count()))
    cmp = spark.createDataFrame(
        rows, "metric string, year int, focus double, global_median double, p25 double, p75 double, "
              "focus_percentile double, n_countries long")
    _save(spark, cmp, "rq3_focus_vs_world")


# ------------------------------------------------------------------------ RQ4
def rq4_outcomes(spark: SparkSession) -> None:
    fo = _load(spark, "fact_outcomes").join(_load(spark, "dim_country"), "iso3")
    # hanya baris dengan komposisi hasil lengkap -> penyebut konsisten
    fo = fo.filter(F.col("year") >= START_YEAR).filter(
        F.col("succ").isNotNull() & F.col("fail").isNotNull() & F.col("died").isNotNull() & F.col("lost").isNotNull()
    )

    def agg(g):
        return g.agg(
            F.sum("coh").alias("cohort_size"), F.sum("succ").alias("succ"), F.sum("fail").alias("fail"),
            F.sum("died").alias("died"), F.sum("lost").alias("lost"), F.countDistinct("iso3").alias("n_countries"),
            (F.avg(safe_ratio("succ", "coh")) * 100).alias("mean_of_country_success_pct"),
        ).select(
            "*",
            (safe_ratio("succ", "cohort_size") * 100).alias("success_pct"),
            (safe_ratio("fail", "cohort_size") * 100).alias("fail_pct"),
            (safe_ratio("died", "cohort_size") * 100).alias("died_pct"),
            (safe_ratio("lost", "cohort_size") * 100).alias("lost_pct"),
            (F.greatest(F.lit(0.0), F.col("cohort_size") - F.col("succ") - F.col("fail") - F.col("died") - F.col("lost"))
             / F.col("cohort_size") * 100).alias("not_evaluated_pct"),
        )

    out = _scoped(fo, agg, keys=("cohort", "year"))
    out = out.withColumn("weighting_gap_pp", F.col("success_pct") - F.col("mean_of_country_success_pct"))
    _save(spark, out.orderBy("cohort", "scope", "year"), "rq4_outcomes_scope_year")

    asean = (
        fo.filter(F.col("iso3").isin(ASEAN_ISO3) & (F.col("cohort") == "new_relapse"))
        .select("iso3", "country", "year", "coh", (safe_ratio("succ", "coh") * 100).alias("success_pct"),
                (safe_ratio("lost", "coh") * 100).alias("lost_pct"), (safe_ratio("died", "coh") * 100).alias("died_pct"))
        .orderBy("iso3", "year")
    )
    _save(spark, asean, "rq4_outcomes_asean")


# ------------------------------------------------------------------------ RQ5
def rq5_drtb(spark: SparkSession) -> None:
    n = _notif_enriched(spark).filter(
        (F.col("year") >= 2014) & F.col("rr_confirmed").isNotNull() & F.col("rr_enrolled").isNotNull()
    )

    def agg(g):
        return g.agg(
            F.sum("rr_confirmed").alias("confirmed"), F.sum("rr_enrolled").alias("enrolled"),
            F.countDistinct("iso3").alias("n_countries"),
        ).select("*", (safe_ratio("enrolled", "confirmed") * 100).alias("enrolled_per_confirmed_pct"),
                 (F.col("confirmed") - F.col("enrolled")).alias("gap"))

    _save(spark, _scoped(n, agg).orderBy("scope", "year"), "rq5_drtb_cascade_scope_year")

    n.createOrReplaceTempView("drtb")
    y_max = n.agg(F.max("year")).first()[0]
    gap = spark.sql(
        f"""
        SELECT {y_max} AS year, country, iso3, who_region,
               rr_confirmed AS confirmed, rr_enrolled AS enrolled,
               rr_confirmed - rr_enrolled AS gap,
               ROUND(100 * rr_enrolled / rr_confirmed, 1) AS enrolled_per_confirmed_pct,
               RANK() OVER (ORDER BY rr_confirmed - rr_enrolled DESC) AS gap_rank
        FROM drtb WHERE year = {y_max} AND rr_confirmed >= 50
        ORDER BY gap_rank
        """
    )
    _save(spark, gap, "rq5_drtb_gap_latest")


# ------------------------------------------------------------------------ RQ6
def rq6_hiv_and_diagnosis(spark: SparkSession) -> None:
    n = _notif_enriched(spark).filter(F.col("year") >= START_YEAR)

    def hiv_agg(g):
        cov = F.col("hiv_tested").isNotNull() & (F.col("notified_new_relapse") > 0)
        pos = F.col("hiv_positive").isNotNull() & F.col("hiv_tested").isNotNull() & (F.col("hiv_tested") > 0)
        art = F.col("hiv_on_art").isNotNull() & F.col("hiv_positive").isNotNull() & (F.col("hiv_positive") > 0)
        return g.agg(
            F.sum(F.when(cov, F.least("hiv_tested", "notified_new_relapse"))).alias("tested"),
            F.sum(F.when(cov, F.col("notified_new_relapse"))).alias("notified_with_hiv_data"),
            F.sum(F.when(pos, F.col("hiv_positive"))).alias("positive"),
            F.sum(F.when(pos, F.col("hiv_tested"))).alias("tested_for_pos"),
            F.sum(F.when(art, F.least("hiv_on_art", "hiv_positive"))).alias("on_art"),
            F.sum(F.when(art, F.col("hiv_positive"))).alias("positive_for_art"),
            F.countDistinct(F.when(cov, F.col("iso3"))).alias("n_countries"),
        ).select(
            "*",
            (safe_ratio("tested", "notified_with_hiv_data") * 100).alias("hiv_test_coverage_pct"),
            (safe_ratio("positive", "tested_for_pos") * 100).alias("hiv_positivity_pct"),
            (safe_ratio("on_art", "positive_for_art") * 100).alias("art_coverage_pct"),
        )

    _save(spark, _scoped(n, hiv_agg).orderBy("scope", "year"), "rq6_hiv_cascade_scope_year")

    def dx_agg(g):
        return g.agg(F.sum("lab_confirmed_pulm_new").alias("lab_confirmed"),
                     F.sum("clin_diagnosed_pulm_new").alias("clin_diagnosed"),
                     F.countDistinct("iso3").alias("n_countries")
                     ).select("*", (safe_ratio("lab_confirmed", F.col("lab_confirmed") + F.col("clin_diagnosed")) * 100)
                              .alias("bac_confirmed_share_pct"))

    dx = n.filter(F.col("lab_confirmed_pulm_new").isNotNull() & F.col("clin_diagnosed_pulm_new").isNotNull())
    _save(spark, _scoped(dx, dx_agg).orderBy("scope", "year"), "rq6_diagnosis_scope_year")


# ------------------------------------------------------------------------ RQ7
def rq7_burden(spark: SparkSession) -> None:
    fb = _load(spark, "fact_burden").join(_load(spark, "dim_country"), "iso3", "left")
    fb = fb.withColumn("who_region", F.coalesce("who_region", F.lit("UNK")))

    def agg(g):
        return g.agg(F.sum("incident_cases").alias("incident_cases"), F.sum("deaths").alias("deaths"),
                     F.sum("population").alias("population"), F.countDistinct("iso3").alias("n_countries")
                     ).select("*", (safe_ratio("incident_cases", "population") * 1e5).alias("incidence_per_100k"),
                              (safe_ratio("deaths", "population") * 1e5).alias("mortality_per_100k"))

    _save(spark, _scoped(fb, agg).orderBy("scope", "year"), "rq7_burden_scope_year")

    # Insidensi ASEAN per tahun
    asean = fb.filter(F.col("iso3").isin(ASEAN_ISO3)).select(
        "year", "iso3", "country", "incidence_per_100k", "mortality_per_100k", "prevalence_per_100k", "cdr_pct"
    ).orderBy("iso3", "year")
    _save(spark, asean, "rq7_burden_asean_year")

    # Kesenjangan deteksi pada tahun terakhir file estimasi (2013): estimasi insidensi vs notifikasi
    y = fb.agg(F.max("year")).first()[0]
    est = fb.filter(F.col("year") == y).select("iso3", "country", "who_region", "incident_cases", "population", "cdr_pct")
    notif = _load(spark, "fact_notifications").filter(F.col("year") == y).select("iso3", "notified_new_relapse")
    gap = (
        est.join(notif, "iso3", "left")
        .withColumn("year", F.lit(y))
        .withColumn("gap", F.col("incident_cases") - F.col("notified_new_relapse"))
        .withColumn("notified_per_estimated_pct", safe_ratio("notified_new_relapse", "incident_cases") * 100)
        .withColumn("gap_rank", F.rank().over(Window.orderBy(F.desc("gap"))))
        .withColumn("share_of_global_gap_pct",
                    safe_ratio("gap", F.sum(F.when(F.col("gap") > 0, F.col("gap"))).over(Window.partitionBy())) * 100)
        .orderBy("gap_rank")
    )
    _save(spark, gap, "rq7_detection_gap_2013")

    # Perubahan insidensi 1990 -> 2013 per negara
    first_y = fb.agg(F.min("year")).first()[0]
    a = fb.filter(F.col("year") == first_y).select("iso3", "country", "who_region", F.col("incidence_per_100k").alias("inc_first"))
    b = fb.filter(F.col("year") == y).select("iso3", F.col("incidence_per_100k").alias("inc_last"),
                                              F.col("mortality_per_100k").alias("mort_last"))
    chg = (a.join(b, "iso3")
           .withColumn("change_pct", (safe_ratio("inc_last", "inc_first") - 1) * 100)
           .withColumn("first_year", F.lit(first_y)).withColumn("last_year", F.lit(y))
           .withColumn("rank_inc_last", F.rank().over(Window.orderBy(F.desc("inc_last")))))
    _save(spark, chg.orderBy("rank_inc_last"), "rq7_incidence_change_1990_2013")


# ------------------------------------------------------------------------ runner
def run(spark: SparkSession) -> None:
    for fn in (rq1_trend, rq2_position, rq3_demography, rq4_outcomes, rq5_drtb, rq6_hiv_and_diagnosis, rq7_burden):
        log.info("--- %s", fn.__name__)
        fn(spark)
