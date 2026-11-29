"""Orkestrator pipeline end-to-end.

    python run_pipeline.py                       # semua tahap
    python run_pipeline.py --stages bronze silver
    python run_pipeline.py --source who          # unduh langsung dari WHO (jika jaringan mengizinkan)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

STAGES = ["download", "bronze", "silver", "gold", "ml", "visualize", "report"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--source", choices=["mirror", "who"], default="mirror")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)-9s | %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline")
    spark = None

    def timed(name, fn):
        t0 = time.time()
        log.info("=== %s: mulai", name)
        fn()
        log.info("=== %s: selesai (%.1f dtk)", name, time.time() - t0)

    def need_spark():
        nonlocal spark
        if spark is None:
            from src.spark_session import get_spark
            spark = get_spark()
        return spark

    for stage in [s for s in STAGES if s in args.stages]:
        if stage == "download":
            from src import download_data
            timed(stage, lambda: download_data.download_all(args.source, args.force_download))
        elif stage == "bronze":
            from src import bronze
            timed(stage, lambda: bronze.run(need_spark()))
        elif stage == "silver":
            from src import silver
            timed(stage, lambda: silver.run(need_spark()))
        elif stage == "gold":
            from src import gold
            timed(stage, lambda: gold.run(need_spark()))
        elif stage == "ml":
            from src import ml
            timed(stage, lambda: ml.run(need_spark()))
        elif stage == "visualize":
            from src import visualize
            timed(stage, visualize.run)
        elif stage == "report":
            from src import report
            timed(stage, report.run)
    if spark is not None:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
