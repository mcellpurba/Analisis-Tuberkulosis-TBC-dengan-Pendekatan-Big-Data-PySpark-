"""Konfigurasi terpusat proyek analisis TBC berbasis Big Data (PySpark)."""
from pathlib import Path

# ----------------------------------------------------------------- path
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
LAKE = ROOT / "data" / "lake"
BRONZE, SILVER, GOLD = LAKE / "bronze", LAKE / "silver", LAKE / "gold"
OUT = ROOT / "outputs"
FIG_DIR, TAB_DIR = OUT / "figures", OUT / "tables"

# ----------------------------------------------------------------- fokus analisis
FOCUS_ISO3 = "IDN"
FOCUS_NAME = "Indonesia"
# ASEAN-10 + Timor-Leste (anggota ke-11 sejak Okt 2025)
ASEAN_ISO3 = ["BRN", "KHM", "IDN", "LAO", "MYS", "MMR", "PHL", "SGP", "THA", "VNM", "TLS"]

START_YEAR = 2013      # sejak 2013 WHO memakai definisi "newrel" (kasus baru + kambuh)
BASELINE_YEAR = 2019   # tahun pra-COVID sebagai pembanding
COVID_YEAR = 2020
PROFILE_YEAR = 2022    # tahun profil program (kohort lengkap terbaru untuk TBC-RR)

# ----------------------------------------------------------------- sumber data
_MIRROR_NOTIF = "https://raw.githubusercontent.com/Elvis-1104/Tuberculosis_Analysis_2013-2024/main/raw_data/"
SOURCES = {
    "notifications": {
        "file": "tb_notifications.csv",
        "mirror": _MIRROR_NOTIF + "cases.csv",
        "who": "https://extranet.who.int/tme/generateCSV.asp?ds=notifications",
    },
    "outcomes": {
        "file": "tb_outcomes.csv",
        "mirror": _MIRROR_NOTIF + "treatments.csv",
        "who": "https://extranet.who.int/tme/generateCSV.asp?ds=outcomes",
    },
    "burden": {
        "file": "tb_burden_1990_2013.csv",
        "mirror": "https://raw.githubusercontent.com/The-Vheed/African-Tuberculosis-Data-Analysis/main/tb-burden-country.csv",
        "who": None,  # skema estimasi WHO terbaru berbeda dari file legacy ini
    },
}

# Kolom minimum yang HARUS ada (setelah sanitasi nama) agar pipeline berjalan.
REQUIRED_COLUMNS = {
    "notifications": [
        "country", "iso3", "g_whoregion", "year", "c_newinc", "new_labconf", "new_clindx",
        "newrel_m014", "newrel_f014", "newrel_m65", "newrel_f65", "newrel_hivtest",
        "newrel_hivpos", "newrel_art", "conf_rrmdr", "conf_rr_nfqr", "conf_rr_fqr",
        "conf_rrmdr_tx", "conf_rr_nfqr_tx", "conf_rr_fqr_tx",
    ],
    "outcomes": [
        "iso3", "year", "newrel_coh", "newrel_succ", "newrel_fail", "newrel_died",
        "newrel_lost", "mdr_coh", "mdr_succ", "tbhiv_coh", "tbhiv_succ",
    ],
    "burden": [
        "country_or_territory_name", "iso_3_character_country_territory_code", "region", "year",
        "estimated_total_population_number",
        "estimated_incidence_all_forms_per_100_000_population",
        "estimated_number_of_incident_cases_all_forms",
        "estimated_mortality_of_tb_cases_all_forms_excluding_hiv_per_100_000_population",
        "estimated_number_of_deaths_from_tb_all_forms_excluding_hiv",
        "estimated_prevalence_of_tb_all_forms_per_100_000_population",
        "estimated_hiv_in_incident_tb_percent",
        "case_detection_rate_all_forms_percent",
    ],
}

REGION_LABELS = {
    "AFR": "AFR (Afrika)", "AMR": "AMR (Amerika)", "EMR": "EMR (Mediterania Timur)",
    "EUR": "EUR (Eropa)", "SEA": "SEA (Asia Selatan-Timur)", "WPR": "WPR (Pasifik Barat)",
    "GLOBAL": "Global",
}
