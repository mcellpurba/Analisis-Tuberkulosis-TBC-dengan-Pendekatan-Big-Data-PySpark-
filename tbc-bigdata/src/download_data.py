"""Mengunduh dataset TBC publik ke data/raw/ dan mencatat manifest (SHA-256, ukuran, waktu).

Sumber:
  * mirror  (default) : salinan file CSV unduhan resmi WHO di GitHub (stabil & bisa diakses luas)
  * who               : unduhan langsung dari portal data WHO (https://extranet.who.int/tme/...)

Contoh:
    python -m src.download_data                 # pakai mirror
    python -m src.download_data --source who    # coba langsung dari WHO
    python -m src.download_data --force         # unduh ulang
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_RAW, SOURCES

log = logging.getLogger("download")
MANIFEST = DATA_RAW / "MANIFEST.json"
USER_AGENT = "Mozilla/5.0 (tbc-bigdata coursework project)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 1024:
                raise ValueError(f"respons terlalu kecil ({len(data)} byte) - kemungkinan bukan CSV")
            dest.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log.warning("percobaan %d/%d gagal untuk %s: %s", attempt, retries, url, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Gagal mengunduh {url}: {last_err}")


def download_all(source: str = "mirror", force: bool = False) -> dict:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for name, meta in SOURCES.items():
        dest = DATA_RAW / meta["file"]
        url = meta["who"] if (source == "who" and meta["who"]) else meta["mirror"]
        if dest.exists() and not force:
            log.info("[skip] %s sudah ada (%s)", name, dest.name)
        else:
            log.info("[unduh] %s <- %s", name, url)
            _fetch(url, dest)
        manifest[name] = {
            "file": dest.name,
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": _sha256(dest),
            "retrieved_utc": manifest.get(name, {}).get("retrieved_utc")
            if dest.exists() and not force and name in manifest
            else datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("manifest ditulis: %s", MANIFEST)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["mirror", "who"], default="mirror")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_all(args.source, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
