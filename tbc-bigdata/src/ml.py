"""Analisis lanjutan dengan Spark MLlib.

ML-1  KMeans  : mengelompokkan negara menurut "profil program TBC" (hasil pengobatan, diagnosis, HIV, demografi)
                pada PROFILE_YEAR; k dipilih lewat silhouette.
ML-2  RandomForest : memodelkan tingkat keberhasilan pengobatan (observasi, bukan estimasi model WHO)
                dengan split TEMPORAL (latih <=2020, uji 2021-2023) dan pembanding baseline yang jujur
                (rata-rata global, rata-rata wilayah, dan 'persistensi' = nilai tahun sebelumnya).

Catatan: ini analisis eksploratif/asosiatif - bukan inferensi kausal.
"""
from __future__ import annotations

import logging

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator, RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import FOCUS_ISO3, GOLD, PROFILE_YEAR, SILVER, START_YEAR
from src.gold import _save
from src.transforms import safe_ratio

log = logging.getLogger("ml")
SEED = 42

CLUSTER_FEATURES = [
    "success_pct", "lost_pct", "died_pct", "labconf_share_pct", "hiv_test_cov_pct", "child_share_pct", "male_share_pct",
]
RF_FEATURES = ["labconf_share_pct", "hiv_test_cov_pct", "hiv_pos_pct", "child_share_pct", "male_share_pct", "log_cohort"]
TRAIN_LAST_YEAR = 2020


# ----------------------------------------------------------------------------- fitur
def build_feature_table(spark: SparkSession) -> DataFrame:
    dim = spark.read.parquet(str(SILVER / "dim_country"))
    fn = spark.read.parquet(str(SILVER / "fact_notifications"))
    fo = (
        spark.read.parquet(str(SILVER / "fact_outcomes"))
        .filter((F.col("cohort") == "new_relapse") & (F.col("year") >= START_YEAR) & (F.col("coh") >= 50))
        .filter(F.col("succ").isNotNull() & F.col("fail").isNotNull() & F.col("died").isNotNull() & F.col("lost").isNotNull())
    )
    demo = spark.read.parquet(str(GOLD / "rq3_demography_country_year")).select(
        "iso3", "year", "child_share_pct", F.col("male_share_15plus_pct").alias("male_share_pct")
    )
    out = (
        fo.select("iso3", "year", F.col("coh").alias("cohort_size"),
                  (safe_ratio("succ", "coh") * 100).alias("success_pct"),
                  (safe_ratio("lost", "coh") * 100).alias("lost_pct"),
                  (safe_ratio("fail", "coh") * 100).alias("fail_pct"),
                  (safe_ratio("died", "coh") * 100).alias("died_pct"))
        .join(fn, ["iso3", "year"], "left")
        .join(demo, ["iso3", "year"], "left")
        .join(dim.select("iso3", "country", "who_region"), "iso3")
        .select(
            "iso3", "country", "who_region", "year", "cohort_size", "success_pct", "lost_pct", "died_pct", "fail_pct",
            (safe_ratio("lab_confirmed_pulm_new", F.col("lab_confirmed_pulm_new") + F.col("clin_diagnosed_pulm_new")) * 100)
            .alias("labconf_share_pct"),
            (safe_ratio(F.least("hiv_tested", "notified_new_relapse"), "notified_new_relapse") * 100).alias("hiv_test_cov_pct"),
            (safe_ratio("hiv_positive", "hiv_tested") * 100).alias("hiv_pos_pct"),
            "child_share_pct", "male_share_pct",
            F.log1p("cohort_size").alias("log_cohort"),
        )
        # sisa kohort yang bukan sukses/gagal/meninggal/putus = "tidak dievaluasi" (mis. pindah, belum selesai dicatat)
        .withColumn("not_eval_pct", F.greatest(F.lit(0.0), 100 - F.col("success_pct") - F.col("fail_pct")
                                               - F.col("died_pct") - F.col("lost_pct")))
    )
    return out.cache()


# ----------------------------------------------------------------------------- ML-1
def run_clustering(spark: SparkSession, feats: DataFrame) -> None:
    prof = feats.filter(F.col("year") == PROFILE_YEAR)
    # buang negara yang kehilangan > 2 fitur (imputasi berlebihan = menyesatkan)
    n_missing = sum(F.when(F.col(c).isNull(), 1).otherwise(0) for c in CLUSTER_FEATURES)
    prof = prof.filter(n_missing <= 2)
    n = prof.count()
    log.info("clustering: %d negara pada tahun %d", n, PROFILE_YEAR)

    imputer = Imputer(strategy="median", inputCols=CLUSTER_FEATURES, outputCols=[f"{c}_imp" for c in CLUSTER_FEATURES])
    assembler = VectorAssembler(inputCols=[f"{c}_imp" for c in CLUSTER_FEATURES], outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
    prep = Pipeline(stages=[imputer, assembler, scaler]).fit(prof)
    data = prep.transform(prof).cache()

    scores = []
    evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette", distanceMeasure="squaredEuclidean")
    for k in range(2, 9):
        model = KMeans(k=k, seed=SEED, maxIter=100, featuresCol="features").fit(data)
        scores.append((k, float(evaluator.evaluate(model.transform(data))), float(model.summary.trainingCost)))
    sdf = spark.createDataFrame(scores, "k int, silhouette double, within_ss double")
    _save(spark, sdf, "ml_kmeans_k_scores")

    # k terbaik pada rentang 3..6 (k=2 cenderung hanya memisahkan outlier; k>6 sulit ditafsirkan)
    best_k = max((s for s in scores if 3 <= s[0] <= 6), key=lambda t: t[1])[0]
    log.info("k terpilih = %d", best_k)
    model = KMeans(k=best_k, seed=SEED, maxIter=200, featuresCol="features").fit(data)
    pred = model.transform(data).withColumnRenamed("prediction", "cluster")

    extra = ["fail_pct", "not_eval_pct"]
    cols = ["iso3", "country", "who_region", "year", "cohort_size", "cluster"] + extra + [f"{c}_imp" for c in CLUSTER_FEATURES]
    assign = pred.select(*cols)
    for c in CLUSTER_FEATURES:
        assign = assign.withColumnRenamed(f"{c}_imp", c)
    _save(spark, assign.orderBy("cluster", "country"), "ml_cluster_assignments")

    centroids = assign.groupBy("cluster").agg(
        F.count("*").alias("n_countries"), F.sum("cohort_size").alias("cohort_size_total"),
        *[F.round(F.avg(c), 2).alias(c) for c in CLUSTER_FEATURES + extra],
        F.concat_ws(", ", F.slice(F.array_sort(F.collect_list("iso3")), 1, 12)).alias("example_iso3"),
    ).orderBy("cluster")
    _save(spark, centroids, "ml_cluster_centroids")


# ----------------------------------------------------------------------------- ML-2
def run_regression(spark: SparkSession, feats: DataFrame) -> None:
    w = Window.partitionBy("iso3").orderBy("year")
    df = feats.withColumn("prev_success_pct", F.lag("success_pct").over(w)).cache()

    train = df.filter(F.col("year") <= TRAIN_LAST_YEAR)
    test = df.filter(F.col("year") > TRAIN_LAST_YEAR)
    log.info("regresi: latih=%d baris, uji=%d baris", train.count(), test.count())

    idx = StringIndexer(inputCol="who_region", outputCol="region_idx", handleInvalid="keep")
    ohe = OneHotEncoder(inputCols=["region_idx"], outputCols=["region_vec"], dropLast=False)
    imp = Imputer(strategy="median", inputCols=RF_FEATURES, outputCols=[f"{c}_imp" for c in RF_FEATURES])
    asm = VectorAssembler(inputCols=[f"{c}_imp" for c in RF_FEATURES] + ["region_vec"], outputCol="features")
    rf = RandomForestRegressor(featuresCol="features", labelCol="success_pct", numTrees=300, maxDepth=6,
                               minInstancesPerNode=3, subsamplingRate=0.8, seed=SEED)
    model = Pipeline(stages=[idx, ohe, imp, asm, rf]).fit(train)
    pred = model.transform(test).withColumnRenamed("prediction", "pred_rf")

    # baseline
    glob_mean = train.agg(F.avg("success_pct")).first()[0]
    reg_mean = train.groupBy("who_region").agg(F.avg("success_pct").alias("pred_region"))
    pred = (pred.join(reg_mean, "who_region", "left")
            .withColumn("pred_global", F.lit(glob_mean))
            .withColumn("pred_prev_year", F.col("prev_success_pct"))
            .withColumn("pred_region", F.coalesce("pred_region", F.lit(glob_mean))))

    # bandingkan semua model pada himpunan baris yang SAMA (punya nilai tahun sebelumnya)
    common = pred.filter(F.col("pred_prev_year").isNotNull()).cache()
    rows = []
    for name, col in [("Rata-rata global (baseline)", "pred_global"), ("Rata-rata wilayah WHO (baseline)", "pred_region"),
                      ("Persistensi: nilai tahun sebelumnya (baseline)", "pred_prev_year"), ("Random Forest", "pred_rf")]:
        ev = lambda m: RegressionEvaluator(labelCol="success_pct", predictionCol=col, metricName=m).evaluate(common)  # noqa: E731
        rows.append((name, float(ev("rmse")), float(ev("mae")), float(ev("r2")), common.count()))
    _save(spark, spark.createDataFrame(rows, "model string, rmse double, mae double, r2 double, n_test long"), "ml_regression_metrics")

    # pentingnya fitur
    rf_model = model.stages[-1]
    region_labels = model.stages[0].labels + ["__unknown__"]
    names = RF_FEATURES + [f"region={r}" for r in region_labels][: len(rf_model.featureImportances) - len(RF_FEATURES)]
    imp_rows = [(n, float(v)) for n, v in zip(names, rf_model.featureImportances.toArray())]
    _save(spark, spark.createDataFrame(imp_rows, "feature string, importance double").orderBy(F.desc("importance")),
          "ml_rf_feature_importance")

    _save(spark, common.select("iso3", "country", "who_region", "year", "cohort_size", "success_pct", "pred_rf",
                               "pred_region", "pred_prev_year").orderBy("iso3", "year"), "ml_regression_test_predictions")


def run(spark: SparkSession) -> None:
    feats = build_feature_table(spark)
    _save(spark, feats.orderBy("iso3", "year"), "ml_feature_table")
    run_clustering(spark, feats)
    run_regression(spark, feats)
