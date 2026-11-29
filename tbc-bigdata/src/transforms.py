"""Fungsi transformasi murni (tanpa I/O) agar mudah diuji unit.

Catatan penting Spark 4: ANSI mode aktif secara default, sehingga pembagian dengan nol
dan cast tidak valid melempar error. Karena itu dipakai ``try_divide`` dan ``try_cast``.
"""
from __future__ import annotations

import re
from functools import reduce
from operator import add, or_

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

# --------------------------------------------------------------------------- umum


def sanitize_name(name: str) -> str:
    """'Estimated incidence (all forms)' -> 'estimated_incidence_all_forms' (aman untuk Parquet)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower()).strip("_")


def sanitize_columns(df: DataFrame) -> DataFrame:
    new = [sanitize_name(c) for c in df.columns]
    if len(set(new)) != len(new):
        dup = sorted({c for c in new if new.count(c) > 1})
        raise ValueError(f"Nama kolom bentrok setelah sanitasi: {dup}")
    return df.toDF(*new)


def to_double(df: DataFrame, cols: list[str]) -> DataFrame:
    """Cast aman: nilai yang tidak bisa diubah menjadi NULL (bukan error)."""
    for c in cols:
        if c in df.columns:
            df = df.withColumn(c, F.col(c).try_cast("double"))
    return df


def safe_ratio(num: Column | str, den: Column | str) -> Column:
    """num/den; NULL jika penyebut NULL atau <= 0."""
    num = F.col(num) if isinstance(num, str) else num
    den = F.col(den) if isinstance(den, str) else den
    return F.try_divide(num, F.when(den > 0, den))


def sum_if_any(*cols: str) -> Column:
    """Jumlah kolom dengan NULL dianggap 0, tetapi hasil NULL bila SEMUA kolom NULL."""
    total = reduce(add, [F.coalesce(F.col(c), F.lit(0.0)) for c in cols])
    any_present = reduce(or_, [F.col(c).isNotNull() for c in cols])
    return F.when(any_present, total)


def sum_all_or_null(cols: list[str]) -> Column:
    """Jumlah kolom; NULL jika ada komponen NULL (null-propagating)."""
    return reduce(add, [F.col(c) for c in cols])


# --------------------------------------------------------------- harmonisasi usia
# Negara melaporkan kelompok usia berbeda-beda (opsi pelaporan WHO). Kita seragamkan ke 7 pita
# non-overlap. Setiap pita punya beberapa "resep" yang dicoba berurutan (coalesce).
AGE_RECIPES: dict[str, list[list[str]]] = {
    "0-14": [["014"], ["04", "514"], ["04", "59", "1014"]],
    "15-24": [["1524"], ["1519", "2024"]],
    "25-34": [["2534"]],
    "35-44": [["3544"]],
    "45-54": [["4554"]],
    "55-64": [["5564"]],
    "65+": [["65"]],
}
AGE_ORDER = list(AGE_RECIPES.keys())
SEXES = {"M": "m", "F": "f"}


def harmonized_age_band(df: DataFrame, prefix: str, sex_code: str, band: str) -> Column:
    """Ekspresi kolom untuk satu pita usia ter-harmonisasi (mis. newrel_m + 0-14)."""
    candidates: list[Column] = []
    for recipe in AGE_RECIPES[band]:
        cols = [f"{prefix}_{sex_code}{suffix}" for suffix in recipe]
        if all(c in df.columns for c in cols):
            candidates.append(sum_all_or_null(cols))
    return F.coalesce(*candidates) if candidates else F.lit(None).cast("double")


def agesex_long(df: DataFrame, prefix: str = "newrel", keys: tuple[str, ...] = ("iso3", "year")) -> DataFrame:
    """Ubah tabel lebar (kolom per usia x jenis kelamin) menjadi tabel panjang (tidy).

    Output: keys..., sex ('M'/'F'), age_band, cases (hanya baris tidak-NULL).
    """
    wide_cols: list[tuple[str, str, str]] = []
    selected = [F.col(k) for k in keys]
    for sex_label, sex_code in SEXES.items():
        for band in AGE_ORDER:
            alias = f"{sex_label}__{band}"
            selected.append(harmonized_age_band(df, prefix, sex_code, band).alias(alias))
            wide_cols.append((sex_label, band, alias))
    wide = df.select(*selected)
    n = len(wide_cols)
    stack_args = ", ".join(f"'{s}', '{b}', `{a}`" for s, b, a in wide_cols)
    long_df = wide.selectExpr(*keys, f"stack({n}, {stack_args}) as (sex, age_band, cases)")
    return long_df.filter(F.col("cases").isNotNull())


# ------------------------------------------------------------ harmonisasi TBC-RR


def confirmed_rr_tb() -> Column:
    """TBC resistan rifampisin/MDR terkonfirmasi.
    <=2019: conf_rrmdr; >=2020 WHO memecah menjadi RR tanpa resistensi FQ (nfqr) + dengan FQ (fqr)."""
    return F.coalesce(F.col("conf_rrmdr"), sum_if_any("conf_rr_nfqr", "conf_rr_fqr"))


def enrolled_rr_tb() -> Column:
    """Pasien TBC-RR terkonfirmasi yang memulai pengobatan (harmonisasi dua definisi yang sama)."""
    return F.coalesce(F.col("conf_rrmdr_tx"), sum_if_any("conf_rr_nfqr_tx", "conf_rr_fqr_tx"))
