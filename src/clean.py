"""Step 2 (Mission 1): Data cleaning pipeline with train-only thresholds and full logging."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import (
    NUMERIC_COLS,
    PARIS_TZ,
    SENTINEL_NUMERIC,
    SENTINEL_STRINGS,
    build_column_rename_map,
    ensure_dirs,
)

LogEntry = Dict[str, object]


def _read_raw_text(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    rename_map = build_column_rename_map(df.columns)
    df = df.rename(columns=rename_map)
    return df, rename_map


def _to_bool_predict(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"1", "1.0", "true", "yes"})


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _canonical_zone_key(val: str) -> str:
    s = _strip_accents(str(val))
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Expand/standardize common Paris shorthand tokens
    s = re.sub(r"\bst\b", "saint", s)
    s = re.sub(r"\bste\b", "sainte", s)
    s = re.sub(r"\bpl\b", "place", s)
    s = re.sub(r"\bav\b", "avenue", s)
    s = re.sub(r"\bbd\b", "boulevard", s)
    s = re.sub(r"\bch\b", "champs", s)
    s = re.sub(r"\bnt\b", "notre", s)
    return s


def _add_flag(df: pd.DataFrame, col: str, mask: pd.Series) -> None:
    if col not in df.columns:
        df[col] = 0
    df[col] = (df[col].astype(int) | mask.fillna(False).astype(int)).astype(int)


def _log_if_nonzero(
    log: List[LogEntry],
    problem: str,
    how_found: str,
    rows_train: int,
    rows_test: int,
    action: str,
) -> None:
    if rows_train > 0 or rows_test > 0:
        log.append(
            {
                "problem": problem,
                "how_found": how_found,
                "rows_train": int(rows_train),
                "rows_test": int(rows_test),
                "action": action,
            }
        )


def _init_flags(df: pd.DataFrame) -> pd.DataFrame:
    flag_cols = [
        "was_sentinel_fixed",
        "was_negative_or_impossible",
        "was_unit_converted",
        "was_hour_sum_fixed",
        "was_stop_fixed",
        "was_speed_fixed",
        "was_jitter_flagged",
        "was_km_fixed",
        "was_stuck_sensor",
        "was_target_mismatch",
        "was_block_duplicate",
        "was_zone_normalized",
        "was_taxi_id_normalized",
        "was_ts_fixed",
        "was_imputed",
        "is_partial_hour",
    ]
    for c in flag_cols:
        if c not in df.columns:
            df[c] = 0
    return df


# ---------------------------------------------------------------------------
# 1. Normalize taxi IDs
# ---------------------------------------------------------------------------
def _normalize_single_taxi_id(raw: str) -> str:
    s = str(raw).replace("\u00a0", " ").replace("\u200b", "").strip().upper()
    s = re.sub(r"\s+", " ", s)
    # Collapse separators between letter prefix and digit suffix, preserving meaningful digits
    s = re.sub(r"[_\s]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    # Handle leading zeros like TX-007 vs TX-7 ONLY if format is ALPHA-DIGITS
    m = re.fullmatch(r"([A-Z]+)-?(\d+)", s)
    if m:
        prefix, digits = m.group(1), m.group(2)
        return f"{prefix}_{digits.zfill(3)}"
    return s


def fix_taxi_ids(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "taxi_id" not in train.columns:
        return train, test

    # Learn safe canonical mapping format from raw unique values in train
    raw_tr = train["taxi_id"].astype(str)
    raw_te = test["taxi_id"].astype(str)

    # First apply basic strip/upper/separator cleanup
    def basic_clean(s: str) -> str:
        c = s.replace("\u00a0", " ").replace("\u200b", "").strip().upper()
        c = re.sub(r"[\s_\-]+", "_", c).strip("_")
        return c

    tr_basic = raw_tr.map(basic_clean)
    te_basic = raw_te.map(basic_clean)

    # Only unify leading-zero variants when a canonical ID with the same prefix & int value exists in train
    alpha_num_pat = re.compile(r"^([A-Z]+)_?(\d+)$")
    key_counts: Dict[Tuple[str, int], Dict[str, int]] = {}
    for val, cnt in tr_basic.value_counts().items():
        m = alpha_num_pat.match(val)
        if m:
            k = (m.group(1), int(m.group(2)))
            key_counts.setdefault(k, {})[val] = int(cnt)

    canon_map: Dict[str, str] = {}
    for k, variants in key_counts.items():
        best = max(variants.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        for v in variants:
            canon_map[v] = best

    tr_clean = tr_basic.map(lambda v: canon_map.get(v, v))
    te_clean = te_basic.map(lambda v: canon_map.get(v, v))

    tr_changed = raw_tr != tr_clean
    te_changed = raw_te != te_clean

    train["taxi_id"] = tr_clean
    test["taxi_id"] = te_clean
    _add_flag(train, "was_taxi_id_normalized", tr_changed)
    _add_flag(test, "was_taxi_id_normalized", te_changed)

    _log_if_nonzero(
        log,
        "Inconsistent taxi ID formatting",
        "Compared raw taxi_id strings for whitespace, case, separators, and zero-padding variants",
        int(tr_changed.sum()),
        int(te_changed.sum()),
        "Normalized whitespace/case/separators and unified equivalent numeric-suffix variants using train mode format",
    )
    return train, test


# ---------------------------------------------------------------------------
# 2. Parse mixed timestamps & time zones to Paris local time
# ---------------------------------------------------------------------------
_TZ_HINT_RE = re.compile(r"(?:Z|[+\-]\d{2}:?\d{2}|\bUTC\b|\bGMT\b|\bCET\b|\bCEST\b)", re.IGNORECASE)
_DMY_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}")
_UNIX_RE = re.compile(r"^\d{9,13}(?:\.\d+)?$")


def _parse_mixed_timestamps(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Parse mixed formats & TZ offsets into timezone-naive Europe/Paris local clock hours."""
    raw = series.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    non_standard = pd.Series(False, index=series.index)

    # Identify format buckets
    unix_mask = raw.str.match(_UNIX_RE, na=False)
    tz_mask = (~unix_mask) & raw.str.contains(_TZ_HINT_RE, na=False)
    dmy_mask = (~unix_mask) & (~tz_mask) & raw.str.match(_DMY_RE, na=False)
    iso_mask = (~unix_mask) & (~tz_mask) & (~dmy_mask) & (raw != "")

    if unix_mask.any():
        vals = pd.to_numeric(raw[unix_mask], errors="coerce")
        ms_mask = vals.abs() > 1e11
        sec_vals = vals.where(~ms_mask, vals / 1000.0)
        parsed = pd.to_datetime(sec_vals, unit="s", utc=True, errors="coerce")
        out.loc[unix_mask] = parsed.dt.tz_convert(PARIS_TZ).dt.tz_localize(None)
        non_standard.loc[unix_mask] = True

    if tz_mask.any():
        s_tz = raw[tz_mask].str.replace(r"\bCET\b", "+01:00", regex=True, case=False)
        s_tz = s_tz.str.replace(r"\bCEST\b", "+02:00", regex=True, case=False)
        s_tz = s_tz.str.replace(r"\bGMT\b", "+00:00", regex=True, case=False)
        s_tz = s_tz.str.replace(r"\bUTC\b", "+00:00", regex=True, case=False)
        parsed = pd.to_datetime(s_tz, utc=True, errors="coerce", format="mixed")
        out.loc[tz_mask] = parsed.dt.tz_convert(PARIS_TZ).dt.tz_localize(None)
        non_standard.loc[tz_mask] = True

    if dmy_mask.any():
        parsed = pd.to_datetime(raw[dmy_mask], dayfirst=True, errors="coerce", format="mixed")
        out.loc[dmy_mask] = parsed
        non_standard.loc[dmy_mask] = True

    if iso_mask.any():
        parsed = pd.to_datetime(raw[iso_mask], errors="coerce", format="mixed")
        # Any unparsed strings stay NaT
        out.loc[iso_mask] = parsed
        # Flag strings that aren't standard YYYY-MM-DD HH:MM:SS
        std_iso = raw[iso_mask].str.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?$", na=False)
        non_standard.loc[iso_mask] = ~std_iso

    # Also detect non-exact-hour timestamps (e.g. minute != 0)
    non_hour = out.notna() & ((out.dt.minute != 0) | (out.dt.second != 0))
    non_standard = non_standard | non_hour | (raw.ne("") & out.isna())
    return out, non_standard


def fix_timestamps(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "timestamp" not in train.columns:
        return train, test

    tr_ts, tr_flag = _parse_mixed_timestamps(train["timestamp"])
    te_ts, te_flag = _parse_mixed_timestamps(test["timestamp"])

    train["timestamp"] = tr_ts
    test["timestamp"] = te_ts
    _add_flag(train, "was_ts_fixed", tr_flag)
    _add_flag(test, "was_ts_fixed", te_flag)

    _log_if_nonzero(
        log,
        "Mixed timestamp formats or time zones",
        "Detected TZ offsets/names, DMY slash dates, Unix timestamps, or non-standard/non-hour strings",
        int(tr_flag.sum()),
        int(te_flag.sum()),
        f"Parsed all timestamps to {PARIS_TZ} local clock time (tz-naive)",
    )
    return train, test


# ---------------------------------------------------------------------------
# 3. Exact duplicate rows (never drop test to_predict=1)
# ---------------------------------------------------------------------------
def fix_exact_duplicates(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tr_key_cols = [c for c in train.columns if c not in {"row_id"} and not c.startswith("was_") and c != "is_partial_hour"]
    te_key_cols = [c for c in test.columns if c not in {"row_id", "to_predict"} and not c.startswith("was_") and c != "is_partial_hour"]

    n_tr_before = len(train)
    train = train.drop_duplicates(subset=tr_key_cols, keep="first").reset_index(drop=True)
    tr_dropped = n_tr_before - len(train)

    n_te_before = len(test)
    if "to_predict" in test.columns:
        test = test.copy()
        test["_is_pred_sort"] = _to_bool_predict(test["to_predict"]).astype(int)
        # Keep to_predict = 1 first when deduplicating
        test = test.sort_values("_is_pred_sort", ascending=False, kind="mergesort")
        dup_mask = test.duplicated(subset=te_key_cols, keep="first") & (test["_is_pred_sort"] == 0)
        test = test.loc[~dup_mask].drop(columns=["_is_pred_sort"]).sort_index().reset_index(drop=True)
    else:
        test = test.drop_duplicates(subset=te_key_cols, keep="first").reset_index(drop=True)
    te_dropped = n_te_before - len(test)

    _log_if_nonzero(
        log,
        "Exact duplicate rows",
        "Checked duplicate records across all payload columns (ignoring row_id)",
        tr_dropped,
        te_dropped,
        "Dropped duplicate copies; in test always retained to_predict = 1 rows",
    )
    return train, test


# ---------------------------------------------------------------------------
# 4. Missing values & sentinels (must run before numeric validation & conflict resolution)
# ---------------------------------------------------------------------------
def _parse_numeric_with_sentinels(df: pd.DataFrame, cols: List[str]) -> Tuple[pd.DataFrame, int]:
    sentinel_mask = pd.Series(False, index=df.index)
    for col in cols:
        if col not in df.columns:
            continue
        raw = df[col].astype(str).str.strip()
        low = raw.str.lower()
        str_sent = low.isin(SENTINEL_STRINGS)
        # Remove commas or trailing unit text (e.g. "12.3 km", "45 min") safely when numeric follows
        cleaned = raw.str.replace(",", ".", regex=False)
        cleaned = cleaned.str.replace(r"\s*(km/h|kmh|km|m|min|mins|s|sec)$", "", regex=True, flags=re.IGNORECASE)
        num = pd.to_numeric(cleaned, errors="coerce")

        # Only treat exact sentinel numbers as sentinel where appropriate (avoid -1 on non-count if ambiguous,
        # actually -1 is impossible for all these non-negative taxi metrics!)
        num_sent = num.isin(SENTINEL_NUMERIC)
        non_blank_bad = (raw != "") & num.isna() & (~str_sent)

        # Only count real sentinel anomalies on feature columns (not naturally blank shift-end targets)
        if col != "next_hour_km":
            is_sent = num_sent | (str_sent & (raw != "") & (~low.isin({"nan", "none", "null"}))) | non_blank_bad
            sentinel_mask = sentinel_mask | is_sent

        num = num.mask(str_sent | num_sent)
        df[col] = num.astype(float)

    _add_flag(df, "was_sentinel_fixed", sentinel_mask)
    return df, int(sentinel_mask.sum())


def fix_sentinels(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cols = [c for c in NUMERIC_COLS if c in train.columns or c in test.columns]
    train, n_tr = _parse_numeric_with_sentinels(train, cols)
    test, n_te = _parse_numeric_with_sentinels(test, cols)

    _log_if_nonzero(
        log,
        "Missing-value sentinels and non-numeric tokens",
        f"Scanned numeric columns for sentinel values {sorted(SENTINEL_NUMERIC)} and text tokens (N/A, unknown, error, etc.)",
        n_tr,
        n_te,
        "Replaced sentinels/unparseable tokens with NaN and flagged was_sentinel_fixed",
    )
    return train, test


# ---------------------------------------------------------------------------
# 5. Zone spelling, case, spaces, aliases -> canonical names from train
# ---------------------------------------------------------------------------
def fix_zones(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "zone" not in train.columns:
        return train, test

    tr_raw = train["zone"].astype(str)
    te_raw = test["zone"].astype(str)

    # First replace sentinel strings with NaN
    tr_key = tr_raw.map(lambda s: "" if s.strip().lower() in SENTINEL_STRINGS else _canonical_zone_key(s))
    te_key = te_raw.map(lambda s: "" if s.strip().lower() in SENTINEL_STRINGS else _canonical_zone_key(s))

    # Build canonical names from frequent clean keys in train
    counts = tr_key[tr_key != ""].value_counts()
    if counts.empty:
        return train, test

    # Canonical clusters: pick highest-frequency keys; fold rare keys that match closely (ratio >= 0.84)
    # Also ensure we collapse near-typos into the more frequent form
    canonical_keys: List[str] = []
    key_to_canon_key: Dict[str, str] = {}
    total_rows = len(train)
    for k, cnt in counts.items():
        # Strong cluster seeds appear meaningfully often OR no close canonical exists yet
        matched = None
        best_score = 0.0
        for ck in canonical_keys:
            # Exact token containment for abbreviated aliases vs full name
            score = SequenceMatcher(None, k, ck).ratio()
            k_tokens, ck_tokens = set(k.split()), set(ck.split())
            if k_tokens and ck_tokens and (k_tokens.issubset(ck_tokens) or ck_tokens.issubset(k_tokens)):
                if len(k) >= 4 and len(ck) >= 4:
                    score = max(score, 0.90)
            if score > best_score:
                best_score = score
                matched = ck
        if matched is not None and (best_score >= 0.84 or (cnt < max(5, 0.002 * total_rows) and best_score >= 0.72)):
            key_to_canon_key[k] = matched
        else:
            canonical_keys.append(k)
            key_to_canon_key[k] = k

    # Pretty display name for each canonical key = most common trimmed form in train
    key_to_display: Dict[str, str] = {}
    tmp = pd.DataFrame({"raw": tr_raw.str.strip(), "key": tr_key})
    tmp = tmp[tmp["key"] != ""]
    for ck in canonical_keys:
        matching_keys = [k for k, v in key_to_canon_key.items() if v == ck]
        sub = tmp[tmp["key"].isin(matching_keys)]["raw"]
        key_to_display[ck] = sub.value_counts().index[0]

    def map_zone(raw_val: str, norm_k: str) -> Optional[str]:
        if norm_k == "":
            return np.nan
        if norm_k in key_to_canon_key:
            return key_to_display[key_to_canon_key[norm_k]]
        # Match unseen test variant against train canonical keys
        best_ck = None
        best_score = 0.0
        for ck in canonical_keys:
            score = SequenceMatcher(None, norm_k, ck).ratio()
            nt, ct = set(norm_k.split()), set(ck.split())
            if nt and ct and (nt.issubset(ct) or ct.issubset(nt)) and min(len(norm_k), len(ck)) >= 4:
                score = max(score, 0.90)
            if score > best_score:
                best_score = score
                best_ck = ck
        if best_ck is not None and best_score >= 0.72:
            return key_to_display[best_ck]
        return raw_val.strip()

    tr_mapped = pd.Series([map_zone(r, k) for r, k in zip(tr_raw, tr_key)], index=train.index)
    te_mapped = pd.Series([map_zone(r, k) for r, k in zip(te_raw, te_key)], index=test.index)

    tr_changed = (tr_raw != tr_mapped.fillna("")) & ~((tr_raw == "") & tr_mapped.isna())
    te_changed = (te_raw != te_mapped.fillna("")) & ~((te_raw == "") & te_mapped.isna())

    train["zone"] = tr_mapped
    test["zone"] = te_mapped
    _add_flag(train, "was_zone_normalized", tr_changed)
    _add_flag(test, "was_zone_normalized", te_changed)

    _log_if_nonzero(
        log,
        "Inconsistent zone spelling, case, spaces, or aliases",
        f"Clustered raw zone labels into {len(canonical_keys)} canonical zones using train-only frequency + fuzzy matching",
        int(tr_changed.sum()),
        int(te_changed.sum()),
        f"Mapped all variants to {len(canonical_keys)} canonical zone names (unknown/sentinel -> NaN)",
    )
    return train, test


# ---------------------------------------------------------------------------
# 6. Same (taxi_id, timestamp) conflicting rows
# ---------------------------------------------------------------------------
def _row_quality_score(df: pd.DataFrame) -> pd.Series:
    score = pd.Series(0.0, index=df.index)
    check_cols = [c for c in ["zone", "km_driven", "active_min", "idle_min", "n_stops", "longest_stop_min", "avg_speed", "max_speed"] if c in df.columns]
    for c in check_cols:
        score += df[c].notna().astype(float)
    if "active_min" in df.columns and "idle_min" in df.columns:
        s = df["active_min"] + df["idle_min"]
        score += ((s >= 50) & (s <= 62)).astype(float) * 2.0
    if "longest_stop_min" in df.columns and "idle_min" in df.columns:
        score += (df["longest_stop_min"] <= df["idle_min"]).astype(float) * 1.5
    if "km_driven" in df.columns:
        score += ((df["km_driven"] >= 0) & (df["km_driven"] <= 150)).astype(float)
    if "avg_speed" in df.columns and "max_speed" in df.columns:
        score += (df["avg_speed"] <= df["max_speed"]).astype(float)
    return score


def fix_duplicate_taxi_hours(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "taxi_id" not in train.columns or "timestamp" not in train.columns:
        return train, test

    def resolve(df: pd.DataFrame, is_test: bool) -> Tuple[pd.DataFrame, int]:
        n_before = len(df)
        df = df.copy()
        df["_qscore"] = _row_quality_score(df)
        df["_pred_prio"] = _to_bool_predict(df["to_predict"]).astype(int) if (is_test and "to_predict" in df.columns) else 0
        # Sort so highest priority (to_predict=1 in test) and highest quality come first
        df = df.sort_values(["taxi_id", "timestamp", "_pred_prio", "_qscore"], ascending=[True, True, False, False], kind="mergesort")
        has_key = df["taxi_id"].notna() & df["timestamp"].notna()
        dup = has_key & df.duplicated(subset=["taxi_id", "timestamp"], keep="first")
        # Never drop a test to_predict = 1 row even on conflict
        if is_test and "to_predict" in df.columns:
            dup = dup & (df["_pred_prio"] == 0)
        df = df.loc[~dup].drop(columns=["_qscore", "_pred_prio"]).reset_index(drop=True)
        return df, n_before - len(df)

    train, tr_drop = resolve(train, is_test=False)
    test, te_drop = resolve(test, is_test=True)

    _log_if_nonzero(
        log,
        "Duplicate (taxi_id, timestamp) with conflicting values",
        "Grouped by normalized (taxi_id, timestamp) and found multiple differing records",
        tr_drop,
        te_drop,
        "Kept the row passing the most validity checks (always retaining test to_predict = 1 rows)",
    )
    return train, test


# ---------------------------------------------------------------------------
# 7. Unit errors (metres for km, seconds for minutes)
# ---------------------------------------------------------------------------
def fix_unit_errors(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Fit km upper plausible threshold from train median/IQR (or robust domain cap >= 150 km/h)
    km_cap = 200.0
    if "km_driven" in train.columns:
        valid_km = train["km_driven"].dropna()
        valid_km = valid_km[(valid_km >= 0) & (valid_km < 500)]
        if len(valid_km) > 50:
            km_cap = max(180.0, float(valid_km.quantile(0.999) * 2.0))

    def apply(df: pd.DataFrame) -> int:
        changed = pd.Series(False, index=df.index)
        if "km_driven" in df.columns:
            m = df["km_driven"] > km_cap
            # Convert metres -> km when plausible (resulting km in [0, km_cap])
            convert_m = m & ((df["km_driven"] / 1000.0) <= km_cap)
            # Extra check against speed*time if present
            if "avg_speed" in df.columns and "active_min" in df.columns:
                est = df["avg_speed"] * (df["active_min"].clip(upper=60) / 60.0)
                ratio_ok = est.isna() | (est <= 0.1) | (((df["km_driven"] / 1000.0) / est).between(0.3, 3.0))
                convert_m = convert_m & ratio_ok
            df.loc[convert_m, "km_driven"] = df.loc[convert_m, "km_driven"] / 1000.0
            changed |= convert_m
            _add_flag(df, "was_km_fixed", convert_m)

        for col in ("active_min", "idle_min", "longest_stop_min"):
            if col in df.columns:
                sec_mask = (df[col] > 120.0) & (df[col] <= 3660.0)
                df.loc[sec_mask, col] = df.loc[sec_mask, col] / 60.0
                changed |= sec_mask

        _add_flag(df, "was_unit_converted", changed)
        return int(changed.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Unit errors (metres for km / seconds for minutes)",
        f"Checked km_driven > {km_cap:.1f} (train-derived) and duration fields in (120, 3660]",
        n_tr,
        n_te,
        "Divided metres by 1000 and seconds by 60; flagged was_unit_converted",
    )
    return train, test


# ---------------------------------------------------------------------------
# 8. Negative or impossible values
# ---------------------------------------------------------------------------
def fix_negative_and_impossible(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    bounds = {
        "km_driven": (0.0, 200.0),
        "active_min": (0.0, 60.5),
        "idle_min": (0.0, 60.5),
        "n_stops": (0.0, 500.0),
        "longest_stop_min": (0.0, 60.5),
        "avg_speed": (0.0, 180.0),
        "max_speed": (0.0, 220.0),
        "gps_jitter": (0.0, 5000.0),
    }

    def apply(df: pd.DataFrame) -> int:
        bad_any = pd.Series(False, index=df.index)
        for col, (lo, hi) in bounds.items():
            if col not in df.columns:
                continue
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            if bad.any():
                df.loc[bad, col] = np.nan
                bad_any |= bad
                if col == "km_driven":
                    _add_flag(df, "was_km_fixed", bad)
        _add_flag(df, "was_negative_or_impossible", bad_any)
        return int(bad_any.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Negative or physically impossible values",
        "Checked domain bounds (negative metrics, durations > 60.5 min, unrealistic speeds/distances)",
        n_tr,
        n_te,
        "Set impossible values to NaN for causal recomputation/imputation; flagged was_negative_or_impossible",
    )
    return train, test


# ---------------------------------------------------------------------------
# 9. active_min + idle_min far from 60 min (respecting partial hours)
# ---------------------------------------------------------------------------
def fix_active_idle_sum(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not {"active_min", "idle_min"}.issubset(train.columns):
        return train, test

    def apply(df: pd.DataFrame) -> int:
        total = df["active_min"] + df["idle_min"]
        # Mark likely partial hours (first/last hour of a shift gap or total in (0, 55))
        if {"taxi_id", "timestamp"}.issubset(df.columns):
            df_s = df.sort_values(["taxi_id", "timestamp"])
            prev_diff = df_s.groupby("taxi_id")["timestamp"].diff()
            next_diff = df_s.groupby("taxi_id")["timestamp"].diff(-1).abs()
            is_edge = (prev_diff.isna() | (prev_diff != pd.Timedelta(hours=1))) | (
                next_diff.isna() | (next_diff != pd.Timedelta(hours=1))
            )
            is_edge = is_edge.reindex(df.index).fillna(False)
        else:
            is_edge = pd.Series(False, index=df.index)

        partial = is_edge & total.notna() & (total < 55.0) & (total > 0.0)
        _add_flag(df, "is_partial_hour", partial)

        over_60 = total.notna() & (total > 61.0)
        under_full = total.notna() & (total < 50.0) & (~partial)

        # Proportionally rescale rows exceeding 60 min
        scale = 60.0 / total.loc[over_60]
        df.loc[over_60, "active_min"] = df.loc[over_60, "active_min"] * scale
        df.loc[over_60, "idle_min"] = df.loc[over_60, "idle_min"] * scale

        # For non-partial hours severely under 50 min, leave active_min and infer idle_min = 60 - active_min
        # only when active_min is reasonable; otherwise set idle_min to NaN for imputation
        fix_under = under_full & df["active_min"].notna() & (df["active_min"] <= 60.0)
        # Keep suspiciously low totals flagged rather than blindly forcing if both are tiny
        if "km_driven" in df.columns and "avg_speed" in df.columns:
            has_drive = df["km_driven"].fillna(0) > 0
            # Re-derive idle_min from 60 - active_min only when active_min roughly matches km / speed
            df.loc[fix_under & has_drive, "idle_min"] = (60.0 - df.loc[fix_under & has_drive, "active_min"]).clip(lower=0.0)
            df.loc[fix_under & (~has_drive), "idle_min"] = np.nan
        else:
            df.loc[fix_under, "idle_min"] = (60.0 - df.loc[fix_under, "active_min"]).clip(lower=0.0)

        fixed = over_60 | fix_under
        _add_flag(df, "was_hour_sum_fixed", fixed)
        return int(fixed.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "active_min + idle_min inconsistent with a 60-minute hour",
        "Checked sums > 61 min and non-edge sums < 50 min (preserving partial shift-edge hours)",
        n_tr,
        n_te,
        "Rescaled sums > 61 min to 60 min; adjusted non-partial under-reported idle_min to 60 - active_min",
    )
    return train, test


# ---------------------------------------------------------------------------
# 10. longest_stop_min vs idle_min and n_stops consistency
# ---------------------------------------------------------------------------
def fix_stop_consistency(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def apply(df: pd.DataFrame) -> int:
        fixed = pd.Series(False, index=df.index)
        if {"longest_stop_min", "idle_min"}.issubset(df.columns):
            over_idle = df["longest_stop_min"].notna() & df["idle_min"].notna() & (df["longest_stop_min"] > df["idle_min"] + 0.5)
            df.loc[over_idle, "longest_stop_min"] = df.loc[over_idle, "idle_min"]
            fixed |= over_idle

        if {"longest_stop_min", "n_stops"}.issubset(df.columns):
            zero_stops_pos_len = (df["n_stops"] == 0) & (df["longest_stop_min"] > 0.5)
            df.loc[zero_stops_pos_len, "longest_stop_min"] = 0.0
            fixed |= zero_stops_pos_len

            # If n_stops > 0 and longest_stop_min == 0 while idle_min > 0, mark longest_stop_min NaN
            if "idle_min" in df.columns:
                incons_zero = (df["n_stops"] > 0) & (df["longest_stop_min"] == 0) & (df["idle_min"] > 1.0)
                df.loc[incons_zero, "longest_stop_min"] = np.nan
                fixed |= incons_zero

            # If longest_stop_min > 0 and n_stops > 0 and longest_stop_min > idle_min / n_stops? (No, max can be nearly all idle)
            # Round n_stops to non-negative integer
            non_int = df["n_stops"].notna() & (df["n_stops"] != np.round(df["n_stops"]))
            df.loc[non_int, "n_stops"] = np.round(df.loc[non_int, "n_stops"])
            fixed |= non_int

        _add_flag(df, "was_stop_fixed", fixed)
        return int(fixed.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Stop metrics inconsistency (longest_stop_min vs idle_min / n_stops)",
        "Checked longest_stop_min > idle_min + 0.5, n_stops == 0 with positive stop duration, and n_stops > 0 with 0 longest stop",
        n_tr,
        n_te,
        "Capped longest_stop_min at idle_min, zeroed when n_stops == 0, set contradictory zeros to NaN, rounded n_stops",
    )
    return train, test


# ---------------------------------------------------------------------------
# 11. High GPS jitter with inflated km_driven
# ---------------------------------------------------------------------------
def fix_gps_jitter(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not {"gps_jitter", "km_driven"}.issubset(train.columns):
        return train, test

    # Fit jitter threshold strictly on train
    vj = train["gps_jitter"].dropna()
    if len(vj) < 20:
        return train, test
    q1, q3 = float(vj.quantile(0.25)), float(vj.quantile(0.75))
    iqr = q3 - q1
    # Threshold catches extreme tail without flagging normal urban GPS noise
    jitter_thr = max(float(vj.quantile(0.97)), q3 + 2.5 * iqr)

    def apply(df: pd.DataFrame) -> int:
        high_j = df["gps_jitter"].notna() & (df["gps_jitter"] > jitter_thr)
        _add_flag(df, "was_jitter_flagged", high_j)
        if {"avg_speed", "active_min"}.issubset(df.columns):
            est_km = df["avg_speed"] * (df["active_min"].clip(lower=0, upper=60) / 60.0)
            inflated = high_j & est_km.notna() & df["km_driven"].notna() & (df["km_driven"] > est_km * 1.35 + 1.0)
            df.loc[inflated, "km_driven"] = est_km.loc[inflated]
            _add_flag(df, "was_km_fixed", inflated)
            return int(inflated.sum())
        return int(high_j.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "High GPS jitter with inflated km_driven",
        f"Fit jitter threshold on train only (>{jitter_thr:.2f}) and checked km_driven > 1.35*(avg_speed*active_min/60)+1",
        n_tr,
        n_te,
        "Flagged was_jitter_flagged and replaced inflated km_driven with avg_speed * active_min / 60",
    )
    return train, test


# ---------------------------------------------------------------------------
# 12. Stuck sensor (repeated identical consecutive values)
# ---------------------------------------------------------------------------
def fix_stuck_sensors(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sensor_cols = [c for c in ["km_driven", "avg_speed", "max_speed", "gps_jitter"] if c in train.columns]
    if not sensor_cols or not {"taxi_id", "timestamp"}.issubset(train.columns):
        return train, test

    run_len = 4

    def apply(df: pd.DataFrame) -> int:
        df_s = df.sort_values(["taxi_id", "timestamp"])
        gap = df_s.groupby("taxi_id")["timestamp"].diff()
        new_block = gap.isna() | (gap != pd.Timedelta(hours=1))
        stuck_any = pd.Series(False, index=df_s.index)

        for col in sensor_cols:
            vals = df_s[col]
            same_as_prev = (~new_block) & vals.notna() & (vals == vals.shift(1)) & (vals != 0)
            # Group consecutive equal non-zero runs
            grp = (~same_as_prev).cumsum()
            counts = grp.map(grp.value_counts())
            is_stuck = vals.notna() & (vals != 0) & (counts >= run_len)
            if is_stuck.any():
                # Keep the first reading of a run? No, spec says "Flag, NaN" — mark run entries > first reading or all.
                # Setting entire stuck run >= 4 identical non-zero decimals to NaN
                df.loc[df_s.index[is_stuck], col] = np.nan
                stuck_any |= is_stuck
                if col == "km_driven":
                    _add_flag(df, "was_km_fixed", pd.Series(is_stuck.values, index=df_s.index).reindex(df.index).fillna(False))

        stuck_aligned = stuck_any.reindex(df.index).fillna(False)
        _add_flag(df, "was_stuck_sensor", stuck_aligned)
        return int(stuck_aligned.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Repeated identical sensor values (stuck sensor)",
        f"Detected runs of >= {run_len} consecutive identical non-zero hourly readings per taxi",
        n_tr,
        n_te,
        "Set stuck readings to NaN and flagged was_stuck_sensor",
    )
    return train, test


# ---------------------------------------------------------------------------
# 13. avg_speed disagrees with km_driven / active time or exceeds max_speed
# ---------------------------------------------------------------------------
def fix_speed_consistency(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "avg_speed" not in train.columns:
        return train, test

    def apply(df: pd.DataFrame) -> int:
        fixed = pd.Series(False, index=df.index)
        if {"km_driven", "active_min"}.issubset(df.columns):
            can_calc = df["km_driven"].notna() & df["active_min"].notna() & (df["active_min"] >= 5.0)
            calc_spd = (df.loc[can_calc, "km_driven"] / (df.loc[can_calc, "active_min"] / 60.0)).clip(0.0, 180.0)
            cur = df.loc[can_calc, "avg_speed"]
            rel_err = (cur - calc_spd).abs() / np.maximum(calc_spd, 1.0)
            bad_spd = cur.isna() | ((rel_err > 0.25) & ((cur - calc_spd).abs() > 3.0))
            idx_fix = calc_spd.index[bad_spd]
            if len(idx_fix):
                df.loc[idx_fix, "avg_speed"] = calc_spd.loc[idx_fix]
                fixed.loc[idx_fix] = True

        if "max_speed" in df.columns:
            gt_max = df["avg_speed"].notna() & df["max_speed"].notna() & (df["avg_speed"] > df["max_speed"] + 0.5)
            # If max_speed is plausibly corrupted lower than derived avg_speed, raise max_speed? Better: cap avg_speed
            # unless avg_speed was just verified from km/active_min, in which case raise max_speed
            raise_max = gt_max & fixed
            cap_avg = gt_max & (~fixed)
            if raise_max.any():
                df.loc[raise_max, "max_speed"] = df.loc[raise_max, "avg_speed"]
            if cap_avg.any():
                df.loc[cap_avg, "avg_speed"] = df.loc[cap_avg, "max_speed"]
            fixed |= gt_max

        _add_flag(df, "was_speed_fixed", fixed)
        return int(fixed.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Inconsistent avg_speed (vs km/active_min or > max_speed)",
        "Compared avg_speed to km_driven/(active_min/60) (active_min >= 5, >25% & >3 km/h diff) and checked avg_speed > max_speed",
        n_tr,
        n_te,
        "Recomputed avg_speed from km_driven / (active_min / 60) and reconciled avg_speed <= max_speed",
    )
    return train, test


# ---------------------------------------------------------------------------
# 14. Whole days or multi-hour blocks copied / shifted verbatim
# ---------------------------------------------------------------------------
def fix_copied_blocks(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sig_cols = [c for c in ["km_driven", "active_min", "idle_min", "avg_speed"] if c in train.columns]
    if len(sig_cols) < 2 or not {"taxi_id", "timestamp"}.issubset(train.columns):
        return train, test

    window = 4

    def detect(df: pd.DataFrame) -> int:
        df_s = df.sort_values(["taxi_id", "timestamp"])
        # Build rounded row signature
        sigs = df_s[sig_cols].round(2).astype(str).agg("|".join, axis=1)
        seen: Dict[str, Tuple[str, pd.Timestamp]] = {}
        flagged_idx = []
        gap = df_s.groupby("taxi_id")["timestamp"].diff()
        is_contig = gap == pd.Timedelta(hours=1)
        # Check non-zero 4-hour blocks within the same taxi at non-overlapping times
        km_vals = df_s["km_driven"].fillna(0).to_numpy() if "km_driven" in df_s.columns else np.ones(len(df_s))
        taxis = df_s["taxi_id"].to_numpy()
        times = df_s["timestamp"].to_numpy()
        sig_arr = sigs.to_numpy()
        contig_arr = is_contig.fillna(False).to_numpy()
        idxs = df_s.index.to_numpy()

        for i in range(window - 1, len(df_s)):
            if not (contig_arr[i - window + 2 : i + 1].all()):
                continue
            if km_vals[i - window + 1 : i + 1].sum() <= 0.1:
                continue
            block_key = f"{taxis[i]}##" + "||".join(sig_arr[i - window + 1 : i + 1])
            ts_cur = pd.Timestamp(times[i])
            if block_key in seen:
                prev_ts = seen[block_key][1]
                if (ts_cur - prev_ts) >= pd.Timedelta(hours=window):
                    flagged_idx.extend(idxs[i - window + 1 : i + 1].tolist())
            else:
                seen[block_key] = (taxis[i], ts_cur)

        flagged_set = set(flagged_idx)
        mask = df.index.isin(flagged_set)
        _add_flag(df, "was_block_duplicate", pd.Series(mask, index=df.index))
        return int(mask.sum())

    n_tr = detect(train)
    n_te = detect(test)
    _log_if_nonzero(
        log,
        "Copied / repeated multi-hour blocks within a taxi",
        f"Hashed contiguous {window}-hour tuples of {sig_cols} per taxi across distinct timestamps",
        n_tr,
        n_te,
        "Flagged was_block_duplicate for auditing and EDA (no test to_predict rows dropped)",
    )
    return train, test


# ---------------------------------------------------------------------------
# 15. Rebuild shifts, causal imputation, and rebuild/verify train next_hour_km
# ---------------------------------------------------------------------------
def rebuild_shifts(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by (taxi_id, timestamp) and assign shift_id whenever gap != 1 hour."""
    if not {"taxi_id", "timestamp"}.issubset(df.columns):
        df["shift_id"] = "S0"
        return df

    df = df.sort_values(["taxi_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    gap = df.groupby("taxi_id")["timestamp"].diff()
    new_shift = gap.isna() | (gap != pd.Timedelta(hours=1))
    shift_num = new_shift.groupby(df["taxi_id"]).cumsum()
    df["shift_id"] = df["taxi_id"].astype(str) + "_S" + shift_num.astype(str)
    return df


def causal_impute(
    train: pd.DataFrame, test: pd.DataFrame, log: List[LogEntry]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Impute remaining NaNs using only earlier rows in same shift or train-only medians."""
    impute_cols = [c for c in ["km_driven", "active_min", "idle_min", "n_stops", "longest_stop_min", "avg_speed", "max_speed", "gps_jitter"] if c in train.columns]

    # Compute train-only lookup medians BEFORE filling
    tr_hour = train["timestamp"].dt.hour if "timestamp" in train.columns else pd.Series(0, index=train.index)
    zh_medians: Dict[str, pd.Series] = {}
    h_medians: Dict[str, pd.Series] = {}
    g_medians: Dict[str, float] = {}

    for col in impute_cols:
        g_medians[col] = float(train[col].median()) if train[col].notna().any() else 0.0
        h_medians[col] = train.groupby(tr_hour)[col].median()
        if "zone" in train.columns:
            zh_medians[col] = train.groupby([train["zone"], tr_hour])[col].median()

    zone_mode = str(train["zone"].mode().iloc[0]) if ("zone" in train.columns and train["zone"].notna().any()) else "UNKNOWN"

    def apply(df: pd.DataFrame) -> int:
        imputed_any = pd.Series(False, index=df.index)
        if "zone" in df.columns and df["zone"].isna().any():
            # Causal ffill within shift first, then train mode
            z_miss = df["zone"].isna()
            df["zone"] = df.groupby("shift_id")["zone"].ffill().fillna(zone_mode)
            imputed_any |= z_miss

        hr = df["timestamp"].dt.hour if "timestamp" in df.columns else pd.Series(0, index=df.index)
        for col in impute_cols:
            miss = df[col].isna()
            if not miss.any():
                continue
            imputed_any |= miss
            # 1) Causal forward-fill within same shift (strictly past rows only)
            ff = df.groupby("shift_id")[col].ffill()
            df.loc[miss, col] = ff.loc[miss]
            # 2) Train-only (zone, hour) median
            still = df[col].isna()
            if still.any() and col in zh_medians:
                zh_idx = pd.MultiIndex.from_arrays([df.loc[still, "zone"], hr.loc[still]])
                vals = zh_medians[col].reindex(zh_idx).to_numpy()
                df.loc[still, col] = vals
            # 3) Train-only (hour) median
            still = df[col].isna()
            if still.any():
                df.loc[still, col] = hr.loc[still].map(h_medians[col]).to_numpy()
            # 4) Train-only global median
            still = df[col].isna()
            if still.any():
                df.loc[still, col] = g_medians[col]

        # Ensure n_stops stays non-negative integer and longest_stop_min <= idle_min
        if "n_stops" in df.columns:
            df["n_stops"] = np.round(df["n_stops"]).clip(lower=0)
        if {"longest_stop_min", "idle_min"}.issubset(df.columns):
            over = df["longest_stop_min"] > df["idle_min"]
            df.loc[over, "longest_stop_min"] = df.loc[over, "idle_min"]

        _add_flag(df, "was_imputed", imputed_any)
        return int(imputed_any.sum())

    n_tr = apply(train)
    n_te = apply(test)
    _log_if_nonzero(
        log,
        "Remaining missing values imputed causally",
        "Checked NaNs remaining after cleaning/unit/consistency passes",
        n_tr,
        n_te,
        "Filled using shift forward-fill (past rows only), then train-only (zone, hour) median, hour median, and global median",
    )
    return train, test


def rebuild_train_target(train: pd.DataFrame, log: List[LogEntry]) -> pd.DataFrame:
    """Compare raw next_hour_km with next row's cleaned km_driven and rebuild target where next row exists."""
    if not {"km_driven", "timestamp", "taxi_id"}.issubset(train.columns):
        return train

    train = train.sort_values(["taxi_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    next_ts = train.groupby("taxi_id")["timestamp"].shift(-1)
    next_km = train.groupby("taxi_id")["km_driven"].shift(-1)
    has_exact_next = (next_ts - train["timestamp"]) == pd.Timedelta(hours=1)

    if "next_hour_km" in train.columns:
        raw_target = train["next_hour_km"]
        mismatch = has_exact_next & raw_target.notna() & next_km.notna() & ((raw_target - next_km).abs() > 0.05)
        _add_flag(train, "was_target_mismatch", mismatch)
        _log_if_nonzero(
            log,
            "next_hour_km mismatches next row's km_driven",
            "Compared raw next_hour_km against next exact-hour row's cleaned km_driven (|diff| > 0.05 km)",
            int(mismatch.sum()),
            0,
            "Rebuilt train next_hour_km from cleaned next-hour km_driven where the next row exists; flagged was_target_mismatch",
        )
        train["next_hour_km_raw"] = raw_target
        train["next_hour_km"] = np.where(has_exact_next, next_km, np.nan)
    else:
        train["next_hour_km"] = np.where(has_exact_next, next_km, np.nan)
    return train


def run_cleaning(raw_dir: Path, output_dir: Path, processed_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute full Mission 1 cleaning pipeline and return (train_clean, test_clean, log_df)."""
    ensure_dirs(output_dir)
    if processed_dir is None:
        processed_dir = output_dir.parent / "data" / "processed"
    ensure_dirs(processed_dir)

    train, tr_rename = _read_raw_text(raw_dir / "train.csv")
    test, te_rename = _read_raw_text(raw_dir / "test.csv")

    if "to_predict" in test.columns:
        test["to_predict"] = _to_bool_predict(test["to_predict"]).astype(int)
        expected_pred_ids = set(test.loc[test["to_predict"] == 1, "row_id"].astype(str).str.strip()) if "row_id" in test.columns else set()
        expected_pred_count = int(test["to_predict"].sum())
    else:
        expected_pred_ids = set()
        expected_pred_count = 0

    train = _init_flags(train)
    test = _init_flags(test)
    log: List[LogEntry] = []

    # Preserve copy of raw meeting count inputs for Mission 3 data-artefact check
    raw_train_rows = len(train)
    raw_test_rows = len(test)

    # Order matters: IDs, timestamps, duplicates BEFORE shift rebuilds!
    train, test = fix_taxi_ids(train, test, log)
    train, test = fix_timestamps(train, test, log)
    train, test = fix_exact_duplicates(train, test, log)
    train, test = fix_sentinels(train, test, log)
    train, test = fix_zones(train, test, log)
    train, test = fix_duplicate_taxi_hours(train, test, log)
    train, test = fix_unit_errors(train, test, log)
    train, test = fix_negative_and_impossible(train, test, log)
    train, test = fix_active_idle_sum(train, test, log)
    train, test = fix_stop_consistency(train, test, log)
    train, test = fix_gps_jitter(train, test, log)
    train, test = fix_stuck_sensors(train, test, log)
    train, test = fix_speed_consistency(train, test, log)
    train, test = fix_copied_blocks(train, test, log)

    # Rebuild shifts and impute causally
    train = rebuild_shifts(train)
    test = rebuild_shifts(test)
    train, test = causal_impute(train, test, log)

    # Rebuild train target from cleaned km_driven
    train = rebuild_train_target(train, log)

    # Safety assertion: never drop a test row with to_predict = 1
    if "to_predict" in test.columns:
        actual_pred_count = int((test["to_predict"] == 1).sum())
        assert actual_pred_count == expected_pred_count, (
            f"Safety check failed! Dropped to_predict=1 rows: {expected_pred_count} -> {actual_pred_count}"
        )
        if expected_pred_ids and "row_id" in test.columns:
            actual_pred_ids = set(test.loc[test["to_predict"] == 1, "row_id"].astype(str).str.strip())
            assert actual_pred_ids == expected_pred_ids, "Safety check failed! to_predict=1 row_ids changed!"

    # Save cleaned data & cleaning log
    log_df = pd.DataFrame(log, columns=["problem", "how_found", "rows_train", "rows_test", "action"])
    log_path = output_dir / "cleaning_log.csv"
    log_df.to_csv(log_path, index=False)

    train.to_csv(processed_dir / "train_clean.csv", index=False)
    test.to_csv(processed_dir / "test_clean.csv", index=False)

    print(
        f"[clean] Raw train {raw_train_rows:,} -> {len(train):,} | "
        f"Raw test {raw_test_rows:,} -> {len(test):,} (to_predict=1 intact: {expected_pred_count:,})"
    )
    print(f"[clean] Logged {len(log_df)} real data problems to {log_path}")
    return train, test, log_df
