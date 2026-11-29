"""Menyusun outputs/RESULTS.md dari tabel Gold. Semua angka dihitung dari data (tidak diketik manual)."""
from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd

from config import BASELINE_YEAR, COVID_YEAR, DATA_RAW, FOCUS_ISO3, FOCUS_NAME, OUT, PROFILE_YEAR, TAB_DIR
from src.visualize import cluster_labels

log = logging.getLogger("report")

# Konstanta REFERENSI EKSTERNAL (bukan dari dataset): revisi estimasi insidensi Indonesia oleh WHO setelah
# survei prevalensi TB nasional 2013-2014. Sumber: WHO Global Tuberculosis Report 2015 (ringkasan eksekutif).
IDN_REVISED_INCIDENCE = 1_000_000
IDN_REVISED_YEAR = 2014


def _t(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB_DIR / f"{name}.csv")


def n0(x) -> str:
    return f"{x:,.0f}".replace(",", ".")


def n1(x) -> str:
    return f"{x:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def run() -> None:
    L: list[str] = []
    add = L.append

    manifest = json.loads((DATA_RAW / "MANIFEST.json").read_text()) if (DATA_RAW / "MANIFEST.json").exists() else {}
    add("# Hasil Analisis: TBC dengan Pendekatan Big Data (PySpark)\n")
    add(f"_Dibangkitkan otomatis oleh `src/report.py` pada {datetime.now():%Y-%m-%d %H:%M}. "
        "Seluruh angka dihitung dari tabel Gold di `outputs/tables/`._\n")
    if manifest:
        add("**Sumber data (checksum di `data/raw/MANIFEST.json`):** " + "; ".join(
            f"{k}: `{v['file']}` ({v['bytes'] / 1e6:.1f} MB)" for k, v in manifest.items()) + "\n")

    # ---------------------------------------------------------------- DQ
    dq = _t("dq_report")
    add("## 0. Kualitas data\n")
    add(md_table(dq[["check", "table", "n_rows", "n_violations", "severity"]]) + "\n")
    note = dq[dq.check.str.contains("wilayah WHO")].note.iloc[0]
    add(f"> Temuan: {note}\n")

    # ---------------------------------------------------------------- RQ1
    tr = _t("rq1_trend_region_year")
    bal = tr[(tr.panel == "balanced_panel")]
    g = bal[bal.who_region == "GLOBAL"].set_index("year")
    rep = tr[(tr.panel == "as_reported") & (tr.who_region == "GLOBAL")].set_index("year")
    y_last = int(g.index.max())
    reg_last = bal[(bal.year == y_last) & (bal.who_region != "GLOBAL")].sort_values("index_base", ascending=False)
    add("## RQ1. Tren dan pemulihan pasca-COVID\n")
    add(f"- Panel seimbang ({int(g.n_countries.iloc[0])} negara melapor setiap tahun): notifikasi turun "
        f"**{n1(abs(g.loc[COVID_YEAR, 'yoy_pct']))}%** pada {COVID_YEAR} (dari {n0(g.loc[BASELINE_YEAR, 'notified'])} ke {n0(g.loc[COVID_YEAR, 'notified'])}).")
    add(f"- Pada {y_last} notifikasi mencapai **{n1(g.loc[y_last, 'index_base'])}%** dari level {BASELINE_YEAR} "
        f"(seperti dilaporkan, semua negara: {n0(rep.loc[y_last, 'notified'])} kasus dari {int(rep.loc[y_last, 'n_countries'])} negara).")
    add(f"- Pemulihan sangat tidak merata: tertinggi **{reg_last.iloc[0].who_region}** (indeks {n0(reg_last.iloc[0].index_base)}), "
        f"terendah **{reg_last.iloc[-1].who_region}** (indeks {n0(reg_last.iloc[-1].index_base)}).")
    add("- Catatan tafsir: kenaikan notifikasi di atas 2019 dapat mencerminkan perbaikan penemuan kasus (deteksi), "
        "bukan semata kenaikan insidensi. Dataset notifikasi tidak dapat membedakan keduanya.\n")

    # ---------------------------------------------------------------- RQ2
    rk = _t("rq2_focus_rank_by_year").set_index("year")
    top = _t("rq2_top_countries_latest")
    asean = _t("rq2_asean_year"); a_last = asean[asean.year == asean.year.max()]
    first2 = rk[rk["rank"] <= 2].index.min()
    add(f"## RQ2. Posisi {FOCUS_NAME}\n")
    add(f"- {rk.index.max()}: {FOCUS_NAME} peringkat **{int(rk.loc[rk.index.max(), 'rank'])}** dunia dalam notifikasi "
        f"({n0(rk.loc[rk.index.max(), 'notified'])} kasus; **{n1(rk.loc[rk.index.max(), 'share_pct'])}%** dari total yang dinotifikasi).")
    add(f"- Peringkat 3 sampai {first2 - 1}, naik ke peringkat 2 sejak **{first2}**; pangsa naik dari "
        f"{n1(rk.loc[rk.index.min(), 'share_pct'])}% ({rk.index.min()}) menjadi {n1(rk.loc[rk.index.max(), 'share_pct'])}%.")
    add(f"- 8 negara teratas menyumbang {n1(top.iloc[7].cum_share_pct)}% notifikasi tahun {int(top.year.iloc[0])}.")
    idx = asean[asean.iso3 == FOCUS_ISO3].set_index("year").index_base
    add(f"- Di ASEAN+Timor-Leste, {FOCUS_NAME} = **{n1(a_last[a_last.iso3 == FOCUS_ISO3].notified.iloc[0] / a_last.notified.sum() * 100)}%** "
        f"dari notifikasi kawasan; indeks notifikasi (2019=100) turun ke {n0(idx.loc[COVID_YEAR])} pada {COVID_YEAR} lalu naik ke {n0(idx.iloc[-1])}.\n")

    # ---------------------------------------------------------------- RQ3
    dv = _t("rq3_focus_vs_world").set_index("metric")
    add("## RQ3. Siapa yang terdampak (usia & jenis kelamin)\n")
    add(f"- Porsi kasus anak 0-14 tahun: **{n1(dv.loc['child_share_pct', 'focus'])}%** vs median dunia {n1(dv.loc['child_share_pct', 'global_median'])}% "
        f"(persentil ke-{n0(dv.loc['child_share_pct', 'focus_percentile'])} dari {int(dv.loc['child_share_pct', 'n_countries'])} negara).")
    add(f"- Rasio laki:perempuan (15+): **{n1(dv.loc['mf_ratio_15plus', 'focus'])}** vs median dunia {n1(dv.loc['mf_ratio_15plus', 'global_median'])}; "
        "Indonesia relatif lebih seimbang antar jenis kelamin daripada kebanyakan negara.\n")

    # ---------------------------------------------------------------- RQ4
    oc = _t("rq4_outcomes_scope_year")
    nr = oc[oc.cohort == "new_relapse"]
    gl = nr[nr.scope == "GLOBAL"].sort_values("year").iloc[-1]; idn = nr[nr.scope == FOCUS_ISO3].sort_values("year").iloc[-1]
    rr = oc[(oc.cohort == "rr_mdr") & (oc.scope.isin(["GLOBAL", FOCUS_ISO3]))]
    rr_y = int(rr.year.max()); rg = rr[(rr.year == rr_y) & (rr.scope == "GLOBAL")].iloc[0]; ri = rr[(rr.year == rr_y) & (rr.scope == FOCUS_ISO3)]
    add("## RQ4. Hasil pengobatan\n")
    add(f"- Kohort {int(gl.year)}, TBC baru+kambuh: sukses global **{n1(gl.success_pct)}%**; {FOCUS_NAME} **{n1(idn.success_pct)}%** "
        f"(putus berobat {n1(idn.lost_pct)}% vs global {n1(gl.lost_pct)}%).")
    add(f"- **Jebakan agregasi:** rata-rata sederhana tingkat per negara = {n1(gl.mean_of_country_success_pct)}% sedangkan "
        f"rata-rata berbobot kohort = {n1(gl.success_pct)}% (selisih {n1(gl.weighting_gap_pp)} poin). Banyak negara berkohort kecil memiliki tingkat sukses lebih rendah, tetapi dalam rata-rata sederhana tiap negara berbobot sama.")
    if len(ri):
        add(f"- TBC-RR/MDR kohort {rr_y}: sukses global {n1(rg.success_pct)}%; {FOCUS_NAME} {n1(ri.iloc[0].success_pct)}%.\n")

    # ---------------------------------------------------------------- RQ5
    dr = _t("rq5_drtb_cascade_scope_year")
    dg = dr[dr.scope == "GLOBAL"].sort_values("year").iloc[-1]; di = dr[dr.scope == FOCUS_ISO3].sort_values("year")
    gap = _t("rq5_drtb_gap_latest")
    add("## RQ5. Kaskade TBC resistan obat (RR/MDR)\n")
    add(f"- {int(dg.year)}: global {n1(dg.enrolled_per_confirmed_pct)}% pasien TBC-RR terkonfirmasi memulai pengobatan. "
        f"{FOCUS_NAME}: **{n1(di.iloc[-1].enrolled_per_confirmed_pct)}%** ({n0(di.iloc[-1].enrolled)} dari {n0(di.iloc[-1].confirmed)}), "
        f"naik dari {n1(di[di.year == BASELINE_YEAR].enrolled_per_confirmed_pct.iloc[0])}% pada {BASELINE_YEAR}.")
    add("- Tiga negara dengan selisih absolut terbesar (terkonfirmasi - diobati): " + ", ".join(
        f"{r.country} ({n0(r.gap)})" for r in gap.head(3).itertuples()) + ".\n")

    # ---------------------------------------------------------------- RQ6
    hv = _t("rq6_hiv_cascade_scope_year"); dx = _t("rq6_diagnosis_scope_year")
    hg = hv[hv.scope == "GLOBAL"].sort_values("year").iloc[-1]; hi = hv[hv.scope == FOCUS_ISO3].sort_values("year").iloc[-1]
    xg = dx[dx.scope == "GLOBAL"].sort_values("year").iloc[-1]; xi = dx[dx.scope == FOCUS_ISO3].sort_values("year").iloc[-1]
    add("## RQ6. Kaskade TB-HIV dan kualitas diagnosis\n")
    add(f"- {int(hi.year)}: cakupan tes HIV pasien TBC {FOCUS_NAME} **{n1(hi.hiv_test_coverage_pct)}%** vs global {n1(hg.hiv_test_coverage_pct)}%; "
        f"cakupan ART pada TBC-HIV+ **{n1(hi.art_coverage_pct)}%** vs global {n1(hg.art_coverage_pct)}%.")
    add(f"- Proporsi kasus paru baru yang terkonfirmasi bakteriologis: {FOCUS_NAME} **{n1(xi.bac_confirmed_share_pct)}%** vs global {n1(xg.bac_confirmed_share_pct)}%.\n")

    # ---------------------------------------------------------------- RQ7
    bs = _t("rq7_burden_scope_year"); b0 = bs[(bs.scope == "GLOBAL")].sort_values("year")
    b_first, b_last = b0.iloc[0], b0.iloc[-1]
    gp = _t("rq7_detection_gap_2013"); gi = gp[gp.iso3 == FOCUS_ISO3].iloc[0]
    notified_rev = float(rk.loc[IDN_REVISED_YEAR, "notified"])
    add("## RQ7. Beban jangka panjang dan kesenjangan deteksi (estimasi WHO vintage 2013)\n")
    add(f"- Global {int(b_first.year)}->{int(b_last.year)}: insidensi {n1(b_first.incidence_per_100k)} -> {n1(b_last.incidence_per_100k)} per 100 rb; "
        f"mortalitas (HIV-negatif) {n1(b_first.mortality_per_100k)} -> {n1(b_last.mortality_per_100k)} per 100 rb "
        f"({n1((b_last.mortality_per_100k / b_first.mortality_per_100k - 1) * 100)}%).")
    add(f"- Kesenjangan deteksi {int(gi.year)}: {FOCUS_NAME} peringkat **{int(gi.gap_rank)}** (estimasi {n0(gi.incident_cases)}, dinotifikasi "
        f"{n0(gi.notified_new_relapse)}, terdeteksi {n1(gi.notified_per_estimated_pct)}%). Tiga terbesar: " + ", ".join(
            f"{r.country} ({n1(r.share_of_global_gap_pct)}% dari total kesenjangan)" for r in gp.head(3).itertuples()) + ".")
    add(f"- **Analisis sensitivitas (vintage estimasi):** estimasi insidensi Indonesia pada file ini ({n0(gi.incident_cases)}) kemudian direvisi WHO menjadi "
        f"sekitar {n0(IDN_REVISED_INCIDENCE)} setelah survei prevalensi nasional 2013-2014 (WHO Global TB Report 2015). Dengan estimasi revisi, "
        f"notifikasi {IDN_REVISED_YEAR} ({n0(notified_rev)}) hanya setara **{n1(notified_rev / IDN_REVISED_INCIDENCE * 100)}%** dari estimasi, "
        f"bukan {n1(gi.notified_per_estimated_pct)}%. Kesimpulan tentang 'kesenjangan deteksi' sangat bergantung pada vintage estimasi; "
        "untuk analisis terkini gunakan file estimasi WHO terbaru (lihat README).\n")

    # ---------------------------------------------------------------- ML
    ce = _t("ml_cluster_centroids"); names = cluster_labels(ce); asg = _t("ml_cluster_assignments")
    ks = _t("ml_kmeans_k_scores"); best_k = len(ce)
    sil = ks[ks.k == best_k].silhouette.iloc[0]
    idn_c = int(asg[asg.iso3 == FOCUS_ISO3].cluster.iloc[0])
    m = _t("ml_regression_metrics").set_index("model"); imp = _t("ml_rf_feature_importance")
    add(f"## ML-1. Klaster profil program negara ({PROFILE_YEAR}, KMeans k={best_k})\n")
    ce2 = ce.copy(); ce2.insert(1, "label", ce2.cluster.map(names))
    add(md_table(ce2[["cluster", "label", "n_countries", "success_pct", "lost_pct", "died_pct", "not_eval_pct", "labconf_share_pct",
                      "hiv_test_cov_pct", "child_share_pct"]].round(1)) + "\n")
    add(f"- {FOCUS_NAME} masuk **{names[idn_c]}** (klaster {idn_c}), bersama: " + ", ".join(
        asg[(asg.cluster == idn_c) & (asg.iso3 != FOCUS_ISO3)].sort_values("cohort_size", ascending=False).iso3.head(8)) + ".")
    add(f"- **Kekuatan struktur klaster lemah**: silhouette = {sil:.2f} (nilai di bawah 0,25 berarti pemisahan tidak tegas). "
        "Klaster dibaca sebagai pengelompokan deskriptif, bukan tipe yang tegas.\n")
    add("## ML-2. Prediksi keberhasilan pengobatan (uji temporal 2021-2023)\n")
    add(md_table(m.reset_index().round(3)) + "\n")
    rf, reg, prev = m.loc["Random Forest"], m.loc["Rata-rata wilayah WHO (baseline)"], m.loc["Persistensi: nilai tahun sebelumnya (baseline)"]
    add(f"- Random Forest (R²={rf.r2:.2f}) mengalahkan baseline wilayah (R²={reg.r2:.2f}) sehingga indikator program memuat informasi tambahan, "
        f"tetapi **kalah jauh dari baseline persistensi** (R²={prev.r2:.2f}): kinerja negara tahun lalu jauh lebih prediktif daripada fitur program. "
        "Faktor penentu utama kemungkinan berada di luar dataset notifikasi (kapasitas sistem kesehatan, pendanaan, kualitas pencatatan).")
    add(f"- Fitur teratas (impurity importance): {', '.join(imp.head(3).feature)}. Importance berbasis impurity cenderung "
        "menguntungkan fitur kontinu; tafsirkan sebagai asosiasi, bukan sebab-akibat.\n")

    # ---------------------------------------------------------------- keterbatasan
    add("## Keterbatasan\n")
    for s in [
        "Notifikasi (kasus yang dilaporkan) bukan insidensi sebenarnya; perubahan notifikasi dapat berarti perubahan deteksi.",
        "File estimasi beban penyakit di proyek ini berhenti di 2013 (vintage lama); estimasi WHO terbaru berbeda signifikan (contoh Indonesia).",
        "Tahun 2024 memiliki lebih sedikit negara yang melapor; analisis tren memakai panel seimbang untuk mengendalikan bias ini.",
        "Definisi WHO berubah (2013: new_sp -> newrel; 2020: TBC-RR dipecah nfqr/fqr); harmonisasi dilakukan di silver dan diuji unit.",
        "Hasil pengobatan TBC-RR terlambat satu-dua tahun dibanding TBC peka obat; kohort terbaru belum tersedia.",
        "Data ditarik dari mirror GitHub berkas CSV WHO; untuk publikasi, unduh ulang dari portal WHO dan periksa lisensi/ketentuan penggunaan.",
        "Analisis ML bersifat eksploratif dengan n kecil (~160-190 negara); tidak ada klaim kausal.",
    ]:
        add(f"- {s}")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("RESULTS.md ditulis (%d baris)", len(L))
