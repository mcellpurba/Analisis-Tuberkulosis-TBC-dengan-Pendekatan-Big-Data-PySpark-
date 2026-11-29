"""Unit test transformasi inti. Jalankan: pytest -q"""
import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.transforms import (
    agesex_long, confirmed_rr_tb, enrolled_rr_tb, harmonized_age_band, safe_ratio, sanitize_name, sum_if_any,
)


@pytest.fixture(scope="session")
def spark():
    s = (SparkSession.builder.master("local[1]").appName("tests")
         .config("spark.ui.enabled", "false").config("spark.driver.bindAddress", "127.0.0.1")
         .config("spark.driver.host", "127.0.0.1").config("spark.sql.shuffle.partitions", "1").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def test_sanitize_name():
    assert sanitize_name("Estimated incidence (all forms) per 100 000 population") == \
        "estimated_incidence_all_forms_per_100_000_population"
    assert sanitize_name("ISO 3-character country/territory code") == "iso_3_character_country_territory_code"


def test_age_band_prefers_direct_then_components(spark):
    df = spark.createDataFrame(
        [("A", 100.0, 1.0, 2.0, None, None), ("B", None, 30.0, 12.0, None, None), ("C", None, 5.0, None, None, None)],
        "id string, newrel_m014 double, newrel_m04 double, newrel_m514 double, newrel_m1519 double, newrel_m2024 double",
    )
    out = {r["id"]: r["v"] for r in df.select("id", harmonized_age_band(df, "newrel", "m", "0-14").alias("v")).collect()}
    assert out["A"] == 100.0          # kolom langsung diutamakan
    assert out["B"] == 42.0           # 0-4 + 5-14
    assert out["C"] is None           # salah satu komponen hilang -> NULL (tidak menebak)


def test_age_band_15_24_from_5yr_bands(spark):
    df = spark.createDataFrame([(10.0, 7.0)], "newrel_f1519 double, newrel_f2024 double")
    assert df.select(harmonized_age_band(df, "newrel", "f", "15-24")).first()[0] == 17.0


def test_agesex_long_shape_and_no_nulls(spark):
    df = spark.createDataFrame(
        [("IDN", 2024, 10.0, 20.0, 5.0, None)],
        "iso3 string, year int, newrel_m014 double, newrel_f014 double, newrel_m65 double, newrel_f65 double",
    )
    out = agesex_long(df)
    rows = {(r["sex"], r["age_band"]): r["cases"] for r in out.collect()}
    assert rows == {("M", "0-14"): 10.0, ("F", "0-14"): 20.0, ("M", "65+"): 5.0}


def test_rr_tb_definition_harmonization(spark):
    df = spark.createDataFrame(
        [(100.0, None, None, 80.0, None, None),      # definisi lama (<=2019)
         (None, 70.0, 5.0, None, 60.0, 4.0),         # definisi baru (>=2020): nfqr + fqr
         (None, 70.0, None, None, None, None),       # hanya nfqr
         (None, None, None, None, None, None)],
        "conf_rrmdr double, conf_rr_nfqr double, conf_rr_fqr double, conf_rrmdr_tx double, conf_rr_nfqr_tx double, conf_rr_fqr_tx double",
    )
    r = df.select(confirmed_rr_tb().alias("c"), enrolled_rr_tb().alias("e")).collect()
    assert [(x["c"], x["e"]) for x in r] == [(100.0, 80.0), (75.0, 64.0), (70.0, None), (None, None)]


def test_sum_if_any_null_semantics(spark):
    df = spark.createDataFrame([(1.0, None), (None, None)], "a double, b double")
    r = [x[0] for x in df.select(sum_if_any("a", "b")).collect()]
    assert r == [1.0, None]


def test_safe_ratio_never_raises_under_ansi(spark):
    df = spark.createDataFrame([(10.0, 0.0), (10.0, None), (10.0, 4.0), (None, 4.0)], "n double, d double")
    r = [x[0] for x in df.select(safe_ratio("n", "d")).collect()]
    assert r == [None, None, 2.5, None]
