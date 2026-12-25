#!/usr/bin/env python3
"""Single-command end-to-end runner for Operation Paris (Ghost Taxi)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from src.config import (
    DEFAULT_N_SHUFFLES,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    ensure_dirs,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Operation Paris pipeline from raw CSVs to submission.csv")
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Directory containing train.csv, test.csv, sample_submission.csv")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory to write outputs")
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR, help="Directory for cleaned intermediate CSVs")
    p.add_argument("--n-shuffles", type=int, default=DEFAULT_N_SHUFFLES, help="Monte Carlo shuffles for network detection (>= 1000)")
    p.add_argument(
        "--stop-after",
        choices=["first_look", "clean", "eda", "network", "model", "bonus", "report"],
        default="report",
        help="Stop after the specified pipeline stage",
    )
    p.add_argument("--dry-check", action="store_true", help="Verify paths and configuration without running data steps")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(SEED)
    ensure_dirs(args.output_dir, args.output_dir / "plots", args.processed_dir)

    required = [args.raw_dir / "train.csv", args.raw_dir / "test.csv", args.raw_dir / "sample_submission.csv"]
    missing = [str(p) for p in required if not p.exists()]

    if args.dry_check:
        print(f"[dry-check] raw_dir={args.raw_dir} | output_dir={args.output_dir} | missing={missing}")
        return 0

    if missing:
        print("ERROR: Missing required raw input files:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print(
            f"\nPlace train.csv, test.csv, and sample_submission.csv inside {args.raw_dir} "
            "(or pass --raw-dir PATH) and re-run.",
            file=sys.stderr,
        )
        return 1

    # Ensure matplotlib has a writable cache directory (prevents warnings & slow font rebuilds)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/operation_paris_mplcache")

    # Lazy imports keep --dry-check instant even before heavy deps are installed
    from src.first_look import run_first_look
    from src.clean import _read_raw_text, fix_taxi_ids, fix_timestamps, fix_zones, run_cleaning
    from src.eda import run_eda
    from src.network import run_network_detection
    from src.model import run_modeling
    from src.bonus import run_bonus
    from src.report import run_report
    import pandas as pd

    print("=== Step 1: First look (raw text read) ===")
    run_first_look(args.raw_dir, args.output_dir)
    if args.stop_after == "first_look":
        return 0

    print("\n=== Step 2: Mission 1 — Cleaning ===")
    train_clean, test_clean, cleaning_log = run_cleaning(args.raw_dir, args.output_dir, args.processed_dir)
    if args.stop_after == "clean":
        return 0

    print("\n=== Step 3: Mission 2 — EDA & lying column ===")
    eda_info = run_eda(train_clean, test_clean, args.output_dir)
    if args.stop_after == "eda":
        return 0

    print("\n=== Step 4: Mission 3 — Network detection ===")
    # Lightly normalize raw train copy ONLY for the pre-clean vs post-clean artefact check
    raw_train_copy, _ = _read_raw_text(args.raw_dir / "train.csv")
    raw_dummy_test = raw_train_copy.iloc[0:0].copy()
    tmp_log = []
    raw_train_copy, _ = fix_taxi_ids(raw_train_copy, raw_dummy_test, tmp_log)
    raw_train_copy, _ = fix_timestamps(raw_train_copy, raw_dummy_test, tmp_log)
    raw_train_copy, _ = fix_zones(raw_train_copy, raw_dummy_test, tmp_log)
    if "longest_stop_min" in raw_train_copy.columns:
        raw_train_copy["longest_stop_min"] = pd.to_numeric(raw_train_copy["longest_stop_min"], errors="coerce")
    network_info = run_network_detection(
        train_clean,
        args.output_dir,
        raw_train=raw_train_copy,
        n_shuffles=args.n_shuffles,
        seed=SEED,
    )
    if args.stop_after == "network":
        return 0

    print("\n=== Step 5: Mission 4 — Features, validation & submission ===")
    model_info = run_modeling(
        train_clean,
        test_clean,
        args.raw_dir / "sample_submission.csv",
        network_info,
        eda_info,
        args.output_dir,
    )
    if args.stop_after == "model":
        return 0

    print("\n=== Step 6: Bonus — Test-period meetings & impacted rows ===")
    bonus_info = run_bonus(test_clean, network_info, model_info["submission"], args.output_dir)
    if args.stop_after == "bonus":
        return 0

    print("\n=== Step 7: Compile 5-page report draft ===")
    run_report(cleaning_log, eda_info, network_info, model_info, bonus_info, args.output_dir)
    print("\nDone! Check outputs/ for submission.csv, cleaning_log.csv, plots/, bonus.md, and report_draft.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
