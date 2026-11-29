"""Visualisasi hasil (matplotlib/seaborn) dari tabel Gold -> outputs/figures/*.png."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from config import BASELINE_YEAR, COVID_YEAR, FIG_DIR, FOCUS_ISO3, FOCUS_NAME, TAB_DIR  # noqa: E402

log = logging.getLogger("viz")

RED, GREY, DARK = "#c0392b", "#9aa0a6", "#202124"
REGION_COLORS = {"AFR": "#e67e22", "AMR": "#27ae60", "EMR": "#8e44ad", "EUR": "#2980b9", "SEA": "#16a085", "WPR": "#d4ac0d"}
sns.set_theme(style="whitegrid", context="notebook", rc={"axes.spines.top": False, "axes.spines.right": False})
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.titleweight": "bold", "axes.titlesize": 12})

M = FuncFormatter(lambda v, _: f"{v / 1e6:.1f} jt")
K = FuncFormatter(lambda v, _: f"{v / 1e3:.0f} rb")

FEATURE_LABEL = {
    "success_pct": "keberhasilan pengobatan", "lost_pct": "putus berobat", "died_pct": "kematian selama pengobatan",
    "labconf_share_pct": "konfirmasi bakteriologis", "hiv_test_cov_pct": "cakupan tes HIV", "child_share_pct": "porsi kasus anak",
    "male_share_pct": "porsi laki-laki", "not_eval_pct": "kohort tidak dievaluasi",
}


SHORT = {"Democratic Republic of the Congo": "DR Congo", "Lao People's Democratic Republic": "Laos",
         "Brunei Darussalam": "Brunei", "Russian Federation": "Rusia", "United Republic of Tanzania": "Tanzania"}


def _short(series: pd.Series) -> pd.Series:
    return series.replace(SHORT)


def _t(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB_DIR / f"{name}.csv")


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    log.info("gambar: %s.png", name)


def _covid(ax):
    ax.axvspan(COVID_YEAR - 0.5, COVID_YEAR + 0.5, color="#f1c40f", alpha=0.15, lw=0)


def cluster_labels(centroids: pd.DataFrame) -> dict[int, str]:
    """Beri nama deskriptif per klaster dari fitur yang paling menyimpang dari rata-rata semua klaster."""
    feats = [c for c in FEATURE_LABEL if c in centroids.columns]
    z = (centroids[feats] - centroids[feats].mean()) / centroids[feats].std(ddof=0).replace(0, 1)
    out = {}
    for i, row in z.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        txt = " & ".join(f"{FEATURE_LABEL[f]} {'↑' if row[f] > 0 else '↓'}" for f in top)
        out[int(centroids.loc[i, "cluster"])] = f"K{int(centroids.loc[i, 'cluster'])}: {txt}"
    return out


# ---------------------------------------------------------------------------- figures
def fig01_global_trend():
    t = _t("rq1_trend_region_year")
    g = t[t.who_region == "GLOBAL"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rep, bal = g[g.panel == "as_reported"], g[g.panel == "balanced_panel"]
    ax.plot(rep.year, rep.notified, marker="o", color=DARK, label="Seperti dilaporkan (jumlah pelapor berubah)")
    ax.plot(bal.year, bal.notified, marker="s", ls="--", color=RED, label=f"Panel seimbang ({int(bal.n_countries.iloc[0])} negara melapor tiap tahun)")
    _covid(ax)
    v19, v20 = float(bal[bal.year == BASELINE_YEAR].notified.iloc[0]), float(bal[bal.year == COVID_YEAR].notified.iloc[0])
    ax.set_ylim(5.0e6, 9.0e6)
    ax.annotate(f"{(v20 / v19 - 1) * 100:.0f}% (2019→2020)", (COVID_YEAR, v20), xytext=(COVID_YEAR + 0.7, 5.35e6),
                arrowprops=dict(arrowstyle="->", color=DARK), fontsize=10)
    y_last = bal.year.max(); v_last = float(bal[bal.year == y_last].notified.iloc[0])
    ax.annotate(f"{y_last}: {v_last / v19 * 100:.0f}% dari 2019", (y_last, v_last), xytext=(y_last - 3.4, 8.7e6),
                arrowprops=dict(arrowstyle="->", color=DARK), fontsize=10)
    ax.yaxis.set_major_formatter(M); ax.set_xticks(range(2013, int(g.year.max()) + 1))
    ax.set_ylabel("Kasus baru + kambuh dinotifikasi"); ax.set_title("Notifikasi TBC global: jatuh saat COVID-19, lalu melampaui 2019")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    _save(fig, "fig01_tren_notifikasi_global")


def fig02_regional_recovery():
    t = _t("rq1_trend_region_year"); t = t[t.panel == "balanced_panel"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ends = []
    for reg, d in t.groupby("who_region"):
        if reg == "GLOBAL":
            ax.plot(d.year, d.index_base, color="black", lw=3)
        else:
            ax.plot(d.year, d.index_base, color=REGION_COLORS.get(reg, GREY), lw=1.8)
        ends.append([reg, float(d.index_base.iloc[-1])])
    ends.sort(key=lambda e: e[1])
    ypos = [e[1] for e in ends]
    for i in range(1, len(ypos)):                      # geser label agar tidak saling menimpa (jarak min 3,2)
        ypos[i] = max(ypos[i], ypos[i - 1] + 3.2)
    for (reg, y0), y1 in zip(ends, ypos):
        ax.text(t.year.max() + 0.12, y1, f"{reg} ({y0:.0f})", color="black" if reg == "GLOBAL" else REGION_COLORS.get(reg, GREY),
                va="center", fontsize=9, fontweight="bold" if reg == "GLOBAL" else "normal")
    ax.axhline(100, color=GREY, ls=":"); _covid(ax)
    ax.set_xlim(2013, t.year.max() + 1.9); ax.set_ylabel(f"Indeks notifikasi ({BASELINE_YEAR} = 100)")
    ax.set_title("Pemulihan notifikasi per wilayah WHO (panel seimbang)")
    _save(fig, "fig02_pemulihan_regional")


def fig03_top_countries():
    d = _t("rq2_top_countries_latest").head(15).iloc[::-1]
    y = int(d.year.iloc[0]); full = _t("rq2_top_countries_latest")
    top8 = full.head(8).share_pct.sum()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(_short(d.country), d.notified, color=[RED if i == FOCUS_ISO3 else "#5f6b7a" for i in d.iso3])
    for _, r in d.iterrows():
        ax.text(r.notified, SHORT.get(r.country, r.country), f"  {r.notified / 1e3:,.0f} rb ({r.share_pct:.1f}%)", va="center", fontsize=8.5)
    ax.xaxis.set_major_formatter(M); ax.set_xlim(0, d.notified.max() * 1.25)
    ax.set_title(f"15 negara dengan notifikasi TBC terbanyak, {y}\n(8 teratas = {top8:.0f}% dari total yang dinotifikasi)")
    _save(fig, "fig03_negara_teratas")


def fig04_asean():
    a = _t("rq2_asean_year"); lat = a[a.year == a.year.max()].sort_values("notified")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].barh(lat.country.str.replace("Lao People's Democratic Republic", "Laos").str.replace("Brunei Darussalam", "Brunei"),
               lat.notified, color=[RED if i == FOCUS_ISO3 else "#5f6b7a" for i in lat.iso3])
    ax[0].set_xscale("log"); ax[0].set_title(f"Notifikasi {int(lat.year.iloc[0])} (skala log)")
    for iso, d in a[a.year >= 2018].groupby("iso3"):
        foc = iso == FOCUS_ISO3
        ax[1].plot(d.year, d.index_base, color=RED if foc else GREY, lw=3 if foc else 1.2, alpha=1 if foc else .8)
        ax[1].text(d.year.max() + .08, d.index_base.iloc[-1], iso, fontsize=8, color=RED if foc else "#555", va="center")
    ax[1].axhline(100, color=GREY, ls=":"); _covid(ax[1]); ax[1].set_xlim(2018, a.year.max() + .7)
    ax[1].set_title(f"Indeks notifikasi ASEAN+TLS ({BASELINE_YEAR} = 100)")
    _save(fig, "fig04_asean")


def fig05_pyramid():
    d = _t("rq3_age_sex_focus_latest"); y = int(d.year.iloc[0])
    order = ["0-14", "15-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    m = d[d.sex == "M"].set_index("age_band").loc[order]; f = d[d.sex == "F"].set_index("age_band").loc[order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(order, -m.pct_of_total, color="#2980b9", label="Laki-laki"); ax.barh(order, f.pct_of_total, color="#e84393", label="Perempuan")
    for i, o in enumerate(order):
        ax.text(-m.pct_of_total[o] - .15, i, f"{m.pct_of_total[o]:.1f}%", ha="right", va="center", fontsize=8)
        ax.text(f.pct_of_total[o] + .15, i, f"{f.pct_of_total[o]:.1f}%", ha="left", va="center", fontsize=8)
    ax.axvline(0, color="black", lw=.8); lim = max(m.pct_of_total.max(), f.pct_of_total.max()) * 1.3
    ax.set_xlim(-lim, lim); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}%"))
    ax.set_title(f"Piramida kasus TBC {FOCUS_NAME} {y} (% dari seluruh kasus)"); ax.legend(frameon=False, loc="lower right")
    _save(fig, "fig05_piramida_usia_jk")


def fig06_outcomes():
    o = _t("rq4_outcomes_scope_year"); o = o[o.cohort == "new_relapse"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for sc, d in o.groupby("scope"):
        if sc in ("GLOBAL", FOCUS_ISO3):
            ax[0].plot(d.year, d.success_pct, lw=3, color="black" if sc == "GLOBAL" else RED, label="Global" if sc == "GLOBAL" else FOCUS_NAME)
        else:
            ax[0].plot(d.year, d.success_pct, lw=1.2, color=REGION_COLORS.get(sc, GREY), alpha=.8, label=sc)
    ax[0].set_ylim(60, 100); ax[0].set_ylabel("% sukses (sembuh + pengobatan lengkap)"); ax[0].legend(ncol=2, fontsize=8, frameon=False)
    ax[0].set_title("Keberhasilan pengobatan (berbobot kohort)")
    d = o[o.scope == FOCUS_ISO3].sort_values("year")
    comp = d.set_index("year")[["success_pct", "not_evaluated_pct", "lost_pct", "died_pct", "fail_pct"]]
    comp.columns = ["Sukses", "Tidak dievaluasi", "Putus berobat", "Meninggal", "Gagal"]
    comp.plot(kind="bar", stacked=True, ax=ax[1], color=["#27ae60", "#bdc3c7", "#e67e22", "#2c3e50", "#c0392b"], width=.8)
    ax[1].set_ylim(0, 100); ax[1].set_xlabel(""); ax[1].set_ylabel("% kohort"); ax[1].set_title(f"Komposisi hasil pengobatan {FOCUS_NAME}")
    ax[1].legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.28))
    _save(fig, "fig06_hasil_pengobatan")


def fig07_weighting():
    o = _t("rq4_outcomes_scope_year"); o = o[(o.cohort == "new_relapse") & (o.scope == "GLOBAL")]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(o.year, o.success_pct, marker="o", color="black", label="Berbobot ukuran kohort (benar secara populasi)")
    ax.plot(o.year, o.mean_of_country_success_pct, marker="s", ls="--", color=RED, label="Rata-rata sederhana tingkat per negara")
    ax.fill_between(o.year, o.mean_of_country_success_pct, o.success_pct, color=RED, alpha=.1)
    gap = o.weighting_gap_pp.iloc[-1]
    ax.annotate(f"selisih {gap:.1f} poin", (o.year.iloc[-1], (o.success_pct.iloc[-1] + o.mean_of_country_success_pct.iloc[-1]) / 2),
                xytext=(o.year.iloc[-1] - 3.2, 83.2), arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.set_ylim(70, 95); ax.set_ylabel("% sukses pengobatan"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Cara mengagregasi mengubah kesimpulan: rata-rata sederhana vs berbobot")
    _save(fig, "fig07_bobot_agregasi")


def fig08_drtb():
    d = _t("rq5_drtb_cascade_scope_year"); g = d[d.scope == "GLOBAL"]; i = d[d.scope == FOCUS_ISO3]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    w = .38
    ax[0].bar(g.year - w / 2, g.confirmed, w, color="#2c3e50", label="TBC-RR terkonfirmasi")
    ax[0].bar(g.year + w / 2, g.enrolled, w, color="#27ae60", label="Memulai pengobatan")
    ax[0].yaxis.set_major_formatter(K); _covid(ax[0]); ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title("Kaskade TBC resistan obat (RR/MDR), global")
    ax[1].plot(g.year, g.enrolled_per_confirmed_pct, color="black", lw=3, marker="o", label="Global")
    ax[1].plot(i.year, i.enrolled_per_confirmed_pct, color=RED, lw=3, marker="o", label=FOCUS_NAME)
    ax[1].set_ylim(30, 105); ax[1].axhline(100, color=GREY, ls=":"); ax[1].set_ylabel("% terkonfirmasi yang memulai pengobatan")
    ax[1].legend(frameon=False); ax[1].set_title("Seberapa banyak yang terdiagnosis benar-benar diobati?")
    _save(fig, "fig08_tbc_resistan_obat")


def fig09_hiv_and_dx():
    h = _t("rq6_hiv_cascade_scope_year"); x = _t("rq6_diagnosis_scope_year")
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    specs = [(h, "hiv_test_coverage_pct", "Cakupan tes HIV pada pasien TBC (%)"), (h, "art_coverage_pct", "Cakupan ART pada TBC-HIV+ (%)"),
             (h, "hiv_positivity_pct", "Positivitas HIV pada yang dites (%)"), (x, "bac_confirmed_share_pct", "Konfirmasi bakteriologis (%)")]
    for a, (df, col, title) in zip(ax, specs):
        for sc, color, lw, lab in [("GLOBAL", "black", 3, "Global"), (FOCUS_ISO3, RED, 3, FOCUS_NAME)]:
            d = df[df.scope == sc]; a.plot(d.year, d[col], color=color, lw=lw, marker="o", ms=4, label=lab)
        a.set_title(title, fontsize=10); _covid(a); a.set_xticks(range(2014, 2025, 2))
    ax[0].legend(frameon=False, fontsize=9)
    _save(fig, "fig09_hiv_dan_diagnosis")


def fig10_detection_gap():
    g = _t("rq7_detection_gap_2013").dropna(subset=["notified_new_relapse"]).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    g = g.assign(country=_short(g.country))
    ax.barh(g.country, g.notified_new_relapse, color="#5f6b7a", label="Dinotifikasi (2013)")
    ax.barh(g.country, g.gap, left=g.notified_new_relapse, color="none", edgecolor=RED, hatch="///", label="Kesenjangan (estimasi − notifikasi)")
    for _, r in g.iterrows():
        ax.text(r.incident_cases, r.country, f"  {r.notified_per_estimated_pct:.0f}% terdeteksi", va="center", fontsize=8.5)
    ax.xaxis.set_major_formatter(M); ax.set_xlim(0, g.incident_cases.max() * 1.28)
    ax.set_title("Kesenjangan deteksi 2013 menurut estimasi WHO (vintage 2013)\n12 negara dengan selisih absolut terbesar")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.text(0.01, -0.02, "Catatan: estimasi Indonesia pada file ini (±460 rb) kemudian direvisi WHO menjadi ±1 juta; lihat README & RESULTS.",
             fontsize=8, style="italic", color="#555")
    _save(fig, "fig10_kesenjangan_deteksi_2013")


def fig11_longterm():
    b = _t("rq7_burden_scope_year")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for a, col, title in [(ax[0], "incidence_per_100k", "Insidensi (per 100 rb penduduk)"), (ax[1], "mortality_per_100k", "Mortalitas, HIV-negatif (per 100 rb)")]:
        for sc, d in b.groupby("scope"):
            if sc in ("GLOBAL", FOCUS_ISO3):
                a.plot(d.year, d[col], lw=3, color="black" if sc == "GLOBAL" else RED, label="Global" if sc == "GLOBAL" else FOCUS_NAME)
            elif sc in REGION_COLORS:
                a.plot(d.year, d[col], lw=1.2, color=REGION_COLORS[sc], alpha=.85, label=sc)
        a.set_title(title)
    ax[0].legend(ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Beban TBC 1990-2013 (estimasi WHO, vintage 2013)", y=1.02, fontweight="bold")
    _save(fig, "fig11_beban_jangka_panjang")


def fig12_clusters():
    a = _t("ml_cluster_assignments"); c = _t("ml_cluster_centroids"); names = cluster_labels(c)
    feats = ["success_pct", "lost_pct", "died_pct", "labconf_share_pct", "hiv_test_cov_pct", "child_share_pct", "male_share_pct"]
    X = (a[feats] - a[feats].mean()) / a[feats].std(ddof=0)
    pc = PCA(n_components=2, random_state=42).fit(X); P = pc.transform(X)
    a["pc1"], a["pc2"] = P[:, 0], P[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.2, 1]})
    pal = sns.color_palette("Set2", n_colors=a.cluster.nunique())
    for k, d in a.groupby("cluster"):
        ax[0].scatter(d.pc1, d.pc2, s=np.clip(d.cohort_size / 4000, 12, 260), color=pal[k], alpha=.75, edgecolor="white", label=names[k])
    for iso in [FOCUS_ISO3, "IND", "CHN", "PHL", "BRA", "NGA", "VNM", "THA", "ZAF", "PAK"]:
        r = a[a.iso3 == iso]
        if len(r):
            r = r.iloc[0]; ax[0].annotate(iso, (r.pc1, r.pc2), fontsize=9, fontweight="bold" if iso == FOCUS_ISO3 else "normal",
                                          color=RED if iso == FOCUS_ISO3 else DARK, xytext=(4, 4), textcoords="offset points")
    ax[0].set_xlabel(f"PC1 ({pc.explained_variance_ratio_[0] * 100:.0f}% varians)"); ax[0].set_ylabel(f"PC2 ({pc.explained_variance_ratio_[1] * 100:.0f}% varians)")
    ax[0].legend(fontsize=8, frameon=False, title="Klaster (ukuran titik = ukuran kohort)", title_fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), markerscale=0.6)
    ax[0].set_title("Profil program TBC negara (KMeans, tahun 2022)")
    cols = feats + ["not_eval_pct"]
    z = (c[cols] - a[cols].mean()) / a[cols].std(ddof=0)
    z.index = [f"{names[int(k)]}  (n={int(n)})" for k, n in zip(c.cluster, c.n_countries)]
    z.columns = [FEATURE_LABEL[x] for x in cols]
    sns.heatmap(z, cmap="RdBu_r", center=0, annot=c[cols].round(1).values, fmt="", annot_kws={"size": 8}, cbar_kws={"label": "z-score vs semua negara"}, ax=ax[1])
    ax[1].set_title("Rata-rata fitur per klaster (angka = nilai asli)"); plt.setp(ax[1].get_xticklabels(), rotation=35, ha="right")
    _save(fig, "fig12_klaster_negara")


def fig13_regression():
    m = _t("ml_regression_metrics"); imp = _t("ml_rf_feature_importance").head(8).iloc[::-1]; p = _t("ml_regression_test_predictions")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    short = ["Rata2 global", "Rata2 wilayah", "Tahun sebelumnya", "Random Forest"]
    cols = ["#bdc3c7", "#bdc3c7", "#27ae60", RED]
    ax[0].bar(short, m.rmse, color=cols)
    for i, (r, r2) in enumerate(zip(m.rmse, m.r2)):
        ax[0].text(i, r + .2, f"{r:.1f}\nR²={r2:.2f}", ha="center", fontsize=9)
    ax[0].set_ylabel("RMSE (poin persen)"); ax[0].set_ylim(0, m.rmse.max() * 1.25); ax[0].tick_params(axis="x", rotation=20)
    ax[0].set_title("Prediksi keberhasilan pengobatan 2021-2023\n(latih ≤2020, uji temporal)")
    ax[1].barh([FEATURE_LABEL.get(f, f.replace("log_cohort", "ukuran kohort (log)").replace("hiv_pos_pct", "positivitas HIV")) for f in imp.feature], imp.importance, color="#5f6b7a")
    ax[1].set_title("Pentingnya fitur (Random Forest)")
    ax[2].scatter(p.success_pct, p.pred_rf, s=np.clip(p.cohort_size / 8000, 8, 120), alpha=.5, color=RED, label="Random Forest")
    ax[2].scatter(p.success_pct, p.pred_prev_year, s=np.clip(p.cohort_size / 8000, 8, 120), alpha=.35, color="#27ae60", label="Tahun sebelumnya")
    lo, hi = 0, 100; ax[2].plot([lo, hi], [lo, hi], color="black", lw=1, ls=":")
    ax[2].set_xlabel("Aktual (%)"); ax[2].set_ylabel("Prediksi (%)"); ax[2].legend(frameon=False, fontsize=9); ax[2].set_title("Aktual vs prediksi (data uji)")
    _save(fig, "fig13_model_prediksi")


def fig14_data_quality():
    m = pd.read_csv(TAB_DIR / "dq_missingness.csv")
    keep = ["notified_new_relapse", "lab_confirmed_pulm_new", "hiv_tested", "hiv_on_art", "rr_confirmed", "rr_enrolled", "outcome_cohort_new_relapse", "outcome_cohort_rr_mdr"]
    pv = m[m.variable.isin(keep)].pivot(index="variable", columns="year", values="n_countries_with_data").loc[keep]
    pv.index = ["Notifikasi kasus", "Konfirmasi lab", "Tes HIV", "ART", "TBC-RR terkonfirmasi", "TBC-RR mulai obat", "Hasil pengobatan (baru+kambuh)", "Hasil pengobatan (RR/MDR)"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(pv.fillna(0), annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "jumlah negara dengan data"}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Kelengkapan data: jumlah negara yang melapor per variabel-tahun (0 = definisi tidak tersedia/belum dirilis)")
    ax.set_xlabel(""); ax.set_ylabel("")
    _save(fig, "fig14_kelengkapan_data")


def run() -> None:
    for fn in [fig01_global_trend, fig02_regional_recovery, fig03_top_countries, fig04_asean, fig05_pyramid, fig06_outcomes,
               fig07_weighting, fig08_drtb, fig09_hiv_and_dx, fig10_detection_gap, fig11_longterm, fig12_clusters,
               fig13_regression, fig14_data_quality]:
        fn()
