"""Step 1: Project setup and first look at raw CSVs (read everything as text first)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import json

import pandas as pd

from .config import (
    EXPECTED_PREDICT_ROWS,
    EXPECTED_TEST_ROWS,
    EXPECTED_TRAIN_ROWS,
    build_column_rename_map,
    ensure_dirs,
)


def _summarize_raw_df(name: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Produce a text-first summary for every column without silent coercion."""
    cols_summary = []
    for col in df.columns:
        s = df[col].fillna("")
        s_stripped = s.astype(str).str.strip()
        n_empty = int((s_stripped == "").sum())
        n_unique = int(s_stripped[s_stripped != ""].nunique())
        non_empty = s_stripped[s_stripped != ""]
        sample_vals = non_empty.value_counts().head(5).index.tolist()

        # Check numeric parseability without altering data
        num = pd.to_numeric(non_empty, errors="coerce")
        frac_numeric = float(num.notna().mean()) if len(non_empty) else 0.0
        col_info: Dict[str, Any] = {
            "column": col,
            "raw_dtype": str(df[col].dtype),
            "n_rows": len(df),
            "n_missing_blank": n_empty,
            "n_unique_nonblank": n_unique,
            "frac_numeric": round(frac_numeric, 4),
            "sample_top_values": sample_vals,
        }
        if frac_numeric >= 0.8 and num.notna().any():
            col_info["numeric_min"] = float(num.min())
            col_info["numeric_max"] = float(num.max())
            col_info["n_non_numeric_tokens"] = int(num.isna().sum())
            if num.isna().any():
                col_info["non_numeric_examples"] = non_empty[num.isna()].unique()[:8].tolist()
        else:
            if len(non_empty):
                col_info["str_min_sample"] = str(non_empty.min())
                col_info["str_max_sample"] = str(non_empty.max())
        cols_summary.append(col_info)

    return {
        "dataset": name,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": list(df.columns),
        "column_profiles": cols_summary,
    }


def run_first_look(raw_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Read raw CSVs as pure text, audit counts/uniqueness/sample alignment, and write summary."""
    ensure_dirs(output_dir)

    train_path = raw_dir / "train.csv"
    test_path = raw_dir / "test.csv"
    sample_path = raw_dir / "sample_submission.csv"

    for p in (train_path, test_path, sample_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing required raw file: {p}. "
                f"Place train.csv, test.csv, and sample_submission.csv in {raw_dir}."
            )

    # Read strictly as strings with no automatic NA parsing
    read_kwargs = dict(dtype=str, keep_default_na=False, na_filter=False)
    train_raw = pd.read_csv(train_path, **read_kwargs)
    test_raw = pd.read_csv(test_path, **read_kwargs)
    sample_raw = pd.read_csv(sample_path, **read_kwargs)

    # Rename maps (for inspection only — never mutate raw files)
    train_map = build_column_rename_map(train_raw.columns)
    test_map = build_column_rename_map(test_raw.columns)
    sample_map = build_column_rename_map(sample_raw.columns)

    train_row_id_col = next((k for k, v in train_map.items() if v == "row_id"), None)
    test_row_id_col = next((k for k, v in test_map.items() if v == "row_id"), None)
    test_pred_col = next((k for k, v in test_map.items() if v == "to_predict"), None)
    sample_row_id_col = next((k for k, v in sample_map.items() if v == "row_id"), None)

    checks: Dict[str, Any] = {
        "train_rows": len(train_raw),
        "train_rows_expected": EXPECTED_TRAIN_ROWS,
        "train_rows_match_brief": len(train_raw) == EXPECTED_TRAIN_ROWS,
        "test_rows": len(test_raw),
        "test_rows_expected": EXPECTED_TEST_ROWS,
        "test_rows_match_brief": len(test_raw) == EXPECTED_TEST_ROWS,
        "sample_rows": len(sample_raw),
        "sample_rows_expected": EXPECTED_PREDICT_ROWS,
        "sample_rows_match_brief": len(sample_raw) == EXPECTED_PREDICT_ROWS,
        "column_rename_train": train_map,
        "column_rename_test": test_map,
    }

    if train_row_id_col:
        ids = train_raw[train_row_id_col].str.strip()
        checks["train_row_id_unique"] = bool(ids.nunique() == len(ids))
        checks["train_row_id_duplicates"] = int(len(ids) - ids.nunique())

    if test_row_id_col:
        ids = test_raw[test_row_id_col].str.strip()
        checks["test_row_id_unique"] = bool(ids.nunique() == len(ids))
        checks["test_row_id_duplicates"] = int(len(ids) - ids.nunique())

    if test_pred_col:
        pred_vals = test_raw[test_pred_col].str.strip().str.lower()
        is_pred = pred_vals.isin({"1", "1.0", "true", "yes"})
        checks["test_to_predict_count"] = int(is_pred.sum())
        checks["test_to_predict_match_brief"] = int(is_pred.sum()) == EXPECTED_PREDICT_ROWS

        if test_row_id_col and sample_row_id_col:
            pred_ids = set(test_raw.loc[is_pred, test_row_id_col].str.strip())
            sample_ids = set(sample_raw[sample_row_id_col].str.strip())
            checks["row_id_exact_match_sample"] = pred_ids == sample_ids
            checks["in_sample_not_test_pred"] = len(sample_ids - pred_ids)
            checks["in_test_pred_not_sample"] = len(pred_ids - sample_ids)

    report = {
        "checks": checks,
        "train": _summarize_raw_df("train", train_raw),
        "test": _summarize_raw_df("test", test_raw),
        "sample_submission": _summarize_raw_df("sample_submission", sample_raw),
    }

    # Write JSON + human-readable Markdown
    (output_dir / "first_look.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# First Look Summary (Raw Text Read)",
        "",
        "## Row Count & ID Checks",
        f"- **train.csv**: {checks['train_rows']:,} rows (brief: {EXPECTED_TRAIN_ROWS:,}, match: `{checks['train_rows_match_brief']}`)",
        f"- **test.csv**: {checks['test_rows']:,} rows (brief: {EXPECTED_TEST_ROWS:,}, match: `{checks['test_rows_match_brief']}`)",
        f"- **sample_submission.csv**: {checks['sample_rows']:,} rows (brief: {EXPECTED_PREDICT_ROWS:,}, match: `{checks['sample_rows_match_brief']}`)",
    ]
    if "test_to_predict_count" in checks:
        lines.append(
            f"- **test `to_predict = 1`**: {checks['test_to_predict_count']:,} "
            f"(match brief: `{checks['test_to_predict_match_brief']}`)"
        )
    if "row_id_exact_match_sample" in checks:
        lines.append(
            f"- **`row_id` exact match with sample_submission**: `{checks['row_id_exact_match_sample']}` "
            f"(missing from test: {checks['in_sample_not_test_pred']}, extra in test: {checks['in_test_pred_not_sample']})"
        )

    for ds_key in ("train", "test"):
        ds = report[ds_key]
        lines.extend([
            "",
            f"## {ds_key}.csv Columns ({ds['n_cols']})",
            "",
            "| column | blank/missing | unique | % numeric | min | max | sample values |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for c in ds["column_profiles"]:
            mn = c.get("numeric_min", c.get("str_min_sample", ""))
            mx = c.get("numeric_max", c.get("str_max_sample", ""))
            samples = ", ".join(str(v) for v in c["sample_top_values"][:3]).replace("|", "\\|")
            lines.append(
                f"| `{c['column']}` | {c['n_missing_blank']} | {c['n_unique_nonblank']} | "
                f"{c['frac_numeric']*100:.1f}% | {mn} | {mx} | {samples} |"
            )

    (output_dir / "first_look.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[first_look] Saved {output_dir / 'first_look.md'}")
    print(
        f"[first_look] train={checks['train_rows']:,}, test={checks['test_rows']:,}, "
        f"sample={checks['sample_rows']:,}, to_predict={checks.get('test_to_predict_count', 'n/a')}"
    )
    return report
