"""Step 5 (Mission 4): Leak-free features, shift-date split, MAE models, diagnostics, and submission."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error

from .config import (
    SEED,
    TRAIN_FIT_END_MD,
    TRAIN_START_MD,
    VAL_END_MD,
    VAL_START_MD,
    ensure_dirs,
    get_data_year,
    make_date,
)

# Check available GBDT libraries (prefer LightGBM, then CatBoost, then sklearn)
def _detect_gbdt_backend() -> str:
    try:
        import lightgbm  # noqa: F401
        return "lightgbm"
    except (ImportError, OSError):
        print("[model] Note: LightGBM unavailable (install libomp via Homebrew on macOS); trying fallback backend.")
    try:
        import catboost  # noqa: F401
        return "catboost"
    except (ImportError, OSError):
        pass
    return "sklearn"


def _matches_expected_meeting_date(ts: pd.Timestamp, pattern: Dict[str, Any]) -> bool:
    if not pattern:
        return False
    ph = pattern.get("primary_hour")
    if ph is None or ts.hour != int(ph):
        return False
    modal_gap = pattern.get("modal_day_interval")
    gap_share = float(pattern.get("modal_interval_share", 0.0))
    wd_share = float(pattern.get("top_weekday_share", 0.0))
    top_wd = pattern.get("top_weekday_num")
    first_meet = pattern.get("first_meeting")

    if modal_gap is not None and modal_gap >= 1 and first_meet and gap_share >= 0.45:
        d0 = pd.Timestamp(first_meet).normalize()
        delta_days = (ts.normalize() - d0).days
        return delta_days >= 0 and (delta_days % int(modal_gap) == 0)
    if top_wd is not None and wd_share >= 0.55:
        return ts.dayofweek == int(top_wd)
    return False


def build_features(
    df: pd.DataFrame,
    network_ids: List[str],
    network_pattern: Dict[str, Any],
    lying_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly causal features using only the current and earlier rows of the same taxi."""
    lying_set = set(lying_cols or [])
    # Always protect against known suspect lying column
    lying_set.add("shift_total_km")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["_orig_idx"] = np.arange(len(out))
    out = out.sort_values(["taxi_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    # Ensure shift_id exists causally (gap != 1 hour starts new shift)
    gap = out.groupby("taxi_id")["timestamp"].diff()
    new_shift = gap.isna() | (gap != pd.Timedelta(hours=1))
    shift_num = new_shift.groupby(out["taxi_id"]).cumsum()
    out["_causal_shift_id"] = out["taxi_id"].astype(str) + "_CS" + shift_num.astype(str)

    # Advance-known calendar features
    next_ts = out["timestamp"] + pd.Timedelta(hours=1)
    out["cur_hour"] = out["timestamp"].dt.hour.astype(float)
    out["cur_weekday"] = out["timestamp"].dt.dayofweek.astype(float)
    out["is_weekend"] = (out["cur_weekday"] >= 5).astype(float)
    out["next_hour"] = next_ts.dt.hour.astype(float)
    out["next_weekday"] = next_ts.dt.dayofweek.astype(float)
    out["next_is_weekend"] = (out["next_weekday"] >= 5).astype(float)
    out["next_hour_sin"] = np.sin(2.0 * np.pi * out["next_hour"] / 24.0)
    out["next_hour_cos"] = np.cos(2.0 * np.pi * out["next_hour"] / 24.0)

    # Shift-level causal features
    out["shift_hour_number"] = (out.groupby("_causal_shift_id").cumcount() + 1).astype(float)
    out["shift_km_so_far"] = out.groupby("_causal_shift_id")["km_driven"].cumsum().astype(float)

    # Past-only (causal) expanding average for this taxi (current & earlier rows only)
    out["taxi_past_avg_km"] = out.groupby("taxi_id")["km_driven"].expanding().mean().reset_index(level=0, drop=True).astype(float)

    # Exact-hour lags 1, 2, 3 (blank / NaN unless row is EXACTLY lag hours earlier)
    lag_source_cols = [c for c in ["km_driven", "active_min", "idle_min", "longest_stop_min"] if c in out.columns]
    lag_cols: List[str] = []
    for lag in (1, 2, 3):
        shifted_ts = out.groupby("taxi_id")["timestamp"].shift(lag)
        exact_match = (out["timestamp"] - shifted_ts) == pd.Timedelta(hours=lag)
        for col in lag_source_cols:
            cname = f"{col}_lag{lag}"
            shifted_val = out.groupby("taxi_id")[col].shift(lag)
            out[cname] = np.where(exact_match, shifted_val, np.nan)
            lag_cols.append(cname)

    # Trailing timestamp-window rolling mean & std of km_driven within shift
    # Since _causal_shift_id only has exact 1-hour contiguous rows, rolling(window) on timestamp = trailing k rows
    roll_cols: List[str] = []
    grp_km = out.groupby("_causal_shift_id")["km_driven"]
    for w in (3, 6):
        m_name = f"km_roll{w}_mean"
        s_name = f"km_roll{w}_std"
        out[m_name] = grp_km.transform(lambda s, ww=w: s.rolling(ww, min_periods=1).mean())
        out[s_name] = grp_km.transform(lambda s, ww=w: s.rolling(ww, min_periods=2).std()).fillna(0.0)
        roll_cols.extend([m_name, s_name])

    # Delta vs lag 1 (short-term momentum)
    if "km_driven_lag1" in out.columns:
        out["km_diff_lag1"] = out["km_driven"] - out["km_driven_lag1"]
        lag_cols.append("km_diff_lag1")

    # Network taxi & next hour matches discovered meeting pattern (no hand-typed IDs!)
    net_set = set(network_ids)
    out["is_network_taxi"] = out["taxi_id"].isin(net_set).astype(float)
    out["is_network_next_meeting"] = [
        1.0 if (tid in net_set and _matches_expected_meeting_date(nts, network_pattern)) else 0.0
        for tid, nts in zip(out["taxi_id"], next_ts)
    ]

    # Collect feature list cleanly
    base_num = [
        c for c in [
            "km_driven", "active_min", "idle_min", "n_stops", "longest_stop_min",
            "avg_speed", "max_speed", "gps_jitter",
        ]
        if c in out.columns and c not in lying_set
    ]
    flag_cols = [c for c in out.columns if (c.startswith("was_") or c == "is_partial_hour") and c not in lying_set]
    cat_cols = ["zone"] if "zone" in out.columns else []
    cal_cols = [
        "cur_hour", "cur_weekday", "is_weekend",
        "next_hour", "next_weekday", "next_is_weekend",
        "next_hour_sin", "next_hour_cos",
    ]
    shift_cols = ["shift_hour_number", "shift_km_so_far", "taxi_past_avg_km"]
    net_cols = ["is_network_taxi", "is_network_next_meeting"]

    feature_cols = base_num + cal_cols + lag_cols + roll_cols + shift_cols + net_cols + flag_cols + cat_cols
    feature_cols = [c for c in feature_cols if c not in lying_set]

    # Restore original row ordering
    out = out.sort_values("_orig_idx").drop(columns=["_orig_idx", "_causal_shift_id"]).reset_index(drop=True)
    return out, feature_cols


def run_truncation_leakage_test(
    train_df: pd.DataFrame,
    network_ids: List[str],
    network_pattern: Dict[str, Any],
    lying_cols: List[str],
    n_checks: int = 8,
) -> Dict[str, Any]:
    """Verify causal invariance: truncating a taxi's history at row t must not change row t's features."""
    rng = np.random.default_rng(SEED)
    t = train_df.copy()
    t["timestamp"] = pd.to_datetime(t["timestamp"])

    full_feat, feat_cols = build_features(t, network_ids, network_pattern, lying_cols)
    num_feat_cols = [c for c in feat_cols if c != "zone" and pd.api.types.is_numeric_dtype(full_feat[c])]

    shift_sizes = t.groupby("shift_id").size()
    long_shifts = shift_sizes[shift_sizes >= 6].index.tolist()
    if not long_shifts:
        return {"passed": True, "n_checks": 0, "note": "No shifts >= 6 hours available."}

    chosen = rng.choice(long_shifts, size=min(n_checks, len(long_shifts)), replace=False)
    mismatches = []
    for sid in chosen:
        # Pick taxi & midpoint timestamp t inside the shift
        s_rows = t[t["shift_id"] == sid].sort_values("timestamp")
        mid_idx = len(s_rows) // 2
        row_t = s_rows.iloc[mid_idx]
        tid = row_t["taxi_id"]
        ts_t = row_t["timestamp"]

        # Truncate that taxi's entire history strictly at timestamp <= ts_t
        taxi_hist = t[(t["taxi_id"] == tid) & (t["timestamp"] <= ts_t)].copy()
        trunc_feat, _ = build_features(taxi_hist, network_ids, network_pattern, lying_cols)

        full_row = full_feat.loc[(full_feat["taxi_id"] == tid) & (full_feat["timestamp"] == ts_t)].iloc[0]
        trunc_row = trunc_feat.loc[(trunc_feat["taxi_id"] == tid) & (trunc_feat["timestamp"] == ts_t)].iloc[0]

        for col in num_feat_cols:
            v1, v2 = full_row[col], trunc_row[col]
            if pd.isna(v1) and pd.isna(v2):
                continue
            if pd.isna(v1) != pd.isna(v2) or not np.isclose(float(v1), float(v2), atol=1e-9, rtol=1e-9):
                mismatches.append({"shift_id": str(sid), "timestamp": str(ts_t), "feature": col, "full": str(v1), "trunc": str(v2)})

    passed = len(mismatches) == 0
    if not passed:
        raise AssertionError(f"Truncation leakage test FAILED! Found {len(mismatches)} mismatches: {mismatches[:5]}")
    return {"passed": passed, "n_checks": int(len(chosen)), "n_features_checked": len(num_feat_cols), "mismatches": mismatches}


def _fit_predict_median_lookup(
    X_fit: pd.DataFrame, y_fit: pd.Series, X_pred: pd.DataFrame
) -> np.ndarray:
    global_med = float(y_fit.median())
    h_med = y_fit.groupby(X_fit["next_hour"]).median()
    if "zone" in X_fit.columns:
        zh_med = y_fit.groupby([X_fit["zone"], X_fit["next_hour"]]).median()
        idx = pd.MultiIndex.from_arrays([X_pred["zone"], X_pred["next_hour"]])
        preds = zh_med.reindex(idx).to_numpy(dtype=float)
    else:
        preds = np.full(len(X_pred), np.nan)
    miss = np.isnan(preds)
    if miss.any():
        preds[miss] = X_pred.loc[miss, "next_hour"].map(h_med).to_numpy(dtype=float)
    miss = np.isnan(preds)
    if miss.any():
        preds[miss] = global_med
    return np.clip(preds, 0.0, None)


def _prepare_matrix(
    X: pd.DataFrame, feature_cols: List[str], zone_categories: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, List[str]]:
    mat = X[feature_cols].copy()
    cats = zone_categories
    if "zone" in mat.columns:
        if cats is None:
            cats = sorted(mat["zone"].dropna().astype(str).unique().tolist())
        mat["zone"] = pd.Categorical(mat["zone"].astype(str), categories=cats)
    return mat, (cats or [])


def _fit_gbdt(
    backend: str,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    seed: int = SEED,
):
    if backend == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        if X_val is not None and y_val is not None:
            model.fit(
                X_fit, y_fit,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            model.fit(X_fit, y_fit)
        return model

    if backend == "catboost":
        from catboost import CatBoostRegressor

        cat_features = ["zone"] if "zone" in X_fit.columns else []
        Xf = X_fit.copy()
        if cat_features:
            Xf["zone"] = Xf["zone"].astype(str)
        model = CatBoostRegressor(
            loss_function="MAE",
            iterations=700,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            verbose=0,
        )
        if X_val is not None and y_val is not None:
            Xv = X_val.copy()
            if cat_features:
                Xv["zone"] = Xv["zone"].astype(str)
            model.fit(Xf, y_fit, cat_features=cat_features, eval_set=(Xv, y_val), early_stopping_rounds=50, verbose=False)
        else:
            model.fit(Xf, y_fit, cat_features=cat_features, verbose=False)
        return model

    # Fallback: scikit-learn HistGradientBoostingRegressor with absolute_error loss
    from sklearn.ensemble import HistGradientBoostingRegressor

    Xf = X_fit.copy()
    cat_mask = []
    for c in Xf.columns:
        if c == "zone":
            Xf[c] = Xf[c].cat.codes.replace(-1, np.nan).astype(float)
            cat_mask.append(True)
        else:
            cat_mask.append(False)

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=350,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=cat_mask if any(cat_mask) else None,
        early_stopping=True if X_val is None else False,
        random_state=seed,
    )
    model.fit(Xf, y_fit)
    return model


def _predict_gbdt(backend: str, model, X_pred: pd.DataFrame) -> np.ndarray:
    Xp = X_pred.copy()
    if backend == "catboost" and "zone" in Xp.columns:
        Xp["zone"] = Xp["zone"].astype(str)
    elif backend == "sklearn" and "zone" in Xp.columns:
        Xp["zone"] = Xp["zone"].cat.codes.replace(-1, np.nan).astype(float)
    return np.asarray(model.predict(Xp), dtype=float)


def _distribution_shift_report(
    train_feat: pd.DataFrame, test_feat: pd.DataFrame, feature_cols: List[str], output_dir: Path
) -> List[Dict[str, Any]]:
    """Diagnostic-only train vs test distribution shift comparison (KS stat & SMD)."""
    rows = []
    for col in feature_cols:
        if col == "zone":
            continue
        a = train_feat[col].dropna().to_numpy(dtype=float)
        b = test_feat[col].dropna().to_numpy(dtype=float)
        if len(a) < 10 or len(b) < 10:
            continue
        ks_stat, ks_p = stats.ks_2samp(a, b)
        std_pool = np.sqrt(0.5 * (np.var(a) + np.var(b)))
        smd = abs(np.mean(a) - np.mean(b)) / max(std_pool, 1e-9)
        rows.append({
            "feature": col,
            "train_mean": round(float(np.mean(a)), 3),
            "test_mean": round(float(np.mean(b)), 3),
            "smd": round(float(smd), 3),
            "ks_stat": round(float(ks_stat), 3),
            "ks_pvalue": round(float(ks_p), 5),
        })
    rows.sort(key=lambda r: r["ks_stat"], reverse=True)
    pd.DataFrame(rows).to_csv(output_dir / "distribution_shift.csv", index=False)
    return rows


def _mae_breakdowns(val_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, y_base: np.ndarray) -> Dict[str, Any]:
    tmp = val_df[["timestamp", "zone"]].copy()
    tmp["date"] = pd.to_datetime(tmp["timestamp"]).dt.date.astype(str)
    tmp["hour"] = (pd.to_datetime(tmp["timestamp"]) + pd.Timedelta(hours=1)).dt.hour
    tmp["abs_err"] = np.abs(y_true - y_pred)
    tmp["base_err"] = np.abs(y_true - y_base)

    by_day = tmp.groupby("date")[["abs_err", "base_err"]].mean().round(3).reset_index().to_dict("records")
    by_hour = tmp.groupby("hour")[["abs_err", "base_err"]].mean().round(3).reset_index().to_dict("records")
    by_zone = (
        tmp.groupby("zone")[["abs_err", "base_err"]].mean().round(3).sort_values("abs_err", ascending=False).reset_index().to_dict("records")
        if "zone" in tmp.columns else []
    )
    return {"by_day": by_day, "by_hour": by_hour, "by_zone": by_zone}


def run_modeling(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission_path: Path,
    network_info: Dict[str, Any],
    eda_info: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Run Mission 4 modeling, leakage checks, distribution diagnostics, and write submission.csv."""
    ensure_dirs(output_dir)

    network_ids = list(network_info.get("network_ids", []))
    network_pattern = dict(network_info.get("pattern", {}))
    lying_cols = list(eda_info.get("lying_column", {}).get("lying_columns", ["shift_total_km"]))

    tr = train.copy()
    te = test.copy()
    tr["timestamp"] = pd.to_datetime(tr["timestamp"])
    te["timestamp"] = pd.to_datetime(te["timestamp"])

    # 1. Automated shift-truncation leakage check before training
    leak_check = run_truncation_leakage_test(tr, network_ids, network_pattern, lying_cols)
    print(f"[model] Truncation leakage test PASSED ({leak_check['n_checks']} shifts × {leak_check['n_features_checked']} features).")

    # 2. Build causal features on train
    tr_feat, feature_cols = build_features(tr, network_ids, network_pattern, lying_cols)

    # For test, prepend train history strictly causally so shifts crossing the train/test boundary keep exact lags
    combined_for_test = pd.concat(
        [
            tr.drop(columns=[c for c in ["next_hour_km", "next_hour_km_raw"] if c in tr.columns]).assign(_is_test=0),
            te.assign(_is_test=1),
        ],
        ignore_index=True,
    )
    comb_feat, _ = build_features(combined_for_test, network_ids, network_pattern, lying_cols)
    te_feat = comb_feat[comb_feat["_is_test"] == 1].drop(columns=["_is_test"]).reset_index(drop=True)

    # Keep only labeled train rows for fitting & validation
    tr_labeled = tr_feat[tr_feat["next_hour_km"].notna()].copy().reset_index(drop=True)

    # 3. Split by shift START date: 1-17 Feb fit, 18-21 Feb validation
    year = get_data_year(tr_labeled["timestamp"])
    fit_start = make_date(year, TRAIN_START_MD)
    fit_end = make_date(year, TRAIN_FIT_END_MD)
    val_start = make_date(year, VAL_START_MD)
    val_end = make_date(year, VAL_END_MD)

    shift_start = tr_labeled.groupby("shift_id")["timestamp"].transform("min").dt.normalize()
    fit_mask = (shift_start >= fit_start) & (shift_start <= fit_end)
    val_mask = (shift_start >= val_start) & (shift_start <= val_end)

    # Graceful fallback if synthetic/custom test dates don't match Feb 1-21
    if fit_mask.sum() < 50 or val_mask.sum() < 20:
        uniq_days = sorted(shift_start.unique())
        cutoff = uniq_days[max(1, int(len(uniq_days) * 0.78))]
        fit_mask = shift_start < cutoff
        val_mask = shift_start >= cutoff
        split_note = f"Fallback chronological shift-start split at {pd.Timestamp(cutoff).date()}"
    else:
        split_note = f"Shift-start split: fit {fit_start.date()}..{fit_end.date()} ({int(fit_mask.sum()):,} rows), val {val_start.date()}..{val_end.date()} ({int(val_mask.sum()):,} rows)"

    df_fit = tr_labeled[fit_mask].reset_index(drop=True)
    df_val = tr_labeled[val_mask].reset_index(drop=True)
    y_fit = df_fit["next_hour_km"].astype(float)
    y_val = df_val["next_hour_km"].astype(float)

    backend = _detect_gbdt_backend()
    print(f"[model] {split_note} | GBDT backend: {backend}")

    # Baseline: current km_driven
    pred_base = np.clip(df_val["km_driven"].to_numpy(dtype=float), 0.0, None)
    mae_base = float(mean_absolute_error(y_val, pred_base))

    # Model 1: Median by (zone, next_hour)
    pred_med = _fit_predict_median_lookup(df_fit, y_fit, df_val)
    mae_med = float(mean_absolute_error(y_val, pred_med))

    # Prepare model matrices
    X_fit_mat, zone_cats = _prepare_matrix(df_fit, feature_cols)
    X_val_mat, _ = _prepare_matrix(df_val, feature_cols, zone_categories=zone_cats)

    # Model 2: GBDT direct target (MAE)
    m_direct = _fit_gbdt(backend, X_fit_mat, y_fit, X_val_mat, y_val, seed=SEED)
    pred_direct = np.clip(_predict_gbdt(backend, m_direct, X_val_mat), 0.0, None)
    mae_direct = float(mean_absolute_error(y_val, pred_direct))

    # Model 3: GBDT residual target (next_hour_km - km_driven)
    y_fit_res = y_fit - df_fit["km_driven"].astype(float)
    y_val_res = y_val - df_val["km_driven"].astype(float)
    m_res = _fit_gbdt(backend, X_fit_mat, y_fit_res, X_val_mat, y_val_res, seed=SEED)
    pred_res = np.clip(df_val["km_driven"].to_numpy(dtype=float) + _predict_gbdt(backend, m_res, X_val_mat), 0.0, None)
    mae_res = float(mean_absolute_error(y_val, pred_res))

    results_table = [
        {"model": "Baseline (current km_driven)", "val_mae": round(mae_base, 4), "delta_vs_baseline": 0.0},
        {"model": "Median by (zone, next_hour)", "val_mae": round(mae_med, 4), "delta_vs_baseline": round(mae_med - mae_base, 4)},
        {"model": f"{backend} direct (MAE)", "val_mae": round(mae_direct, 4), "delta_vs_baseline": round(mae_direct - mae_base, 4)},
        {"model": f"{backend} residual (delta km, MAE)", "val_mae": round(mae_res, 4), "delta_vs_baseline": round(mae_res - mae_base, 4)},
    ]

    # Pick winner among models 1-3 (keep whichever validates best)
    cand_preds = {
        "median_lookup": (mae_med, pred_med),
        "gbdt_direct": (mae_direct, pred_direct),
        "gbdt_residual": (mae_res, pred_res),
    }
    winner_key = min(cand_preds.keys(), key=lambda k: cand_preds[k][0])
    winner_mae, winner_val_pred = cand_preds[winner_key]
    best_iter = None
    if backend == "lightgbm" and winner_key in {"gbdt_direct", "gbdt_residual"}:
        src_m = m_direct if winner_key == "gbdt_direct" else m_res
        best_iter = getattr(src_m, "best_iteration_", None)

    print(f"[model] Val MAE — base={mae_base:.4f}, median={mae_med:.4f}, direct={mae_direct:.4f}, residual={mae_res:.4f} -> WINNER: {winner_key}")

    breakdowns = _mae_breakdowns(df_val, y_val.to_numpy(dtype=float), winner_val_pred, pred_base)

    # Diagnostic train vs test distribution shift (never tuned on!)
    dist_shift = _distribution_shift_report(tr_labeled, te_feat, feature_cols, output_dir)

    # 4. Retrain winner on ALL labeled train rows & predict on test
    X_all_mat, all_zone_cats = _prepare_matrix(tr_labeled, feature_cols)
    X_test_mat, _ = _prepare_matrix(te_feat, feature_cols, zone_categories=all_zone_cats)
    y_all = tr_labeled["next_hour_km"].astype(float)

    if winner_key == "median_lookup":
        test_preds_all = _fit_predict_median_lookup(tr_labeled, y_all, te_feat)
    elif winner_key == "gbdt_direct":
        m_final = _fit_gbdt(backend, X_all_mat, y_all, None, None, seed=SEED)
        if best_iter and backend == "lightgbm":
            import lightgbm as lgb
            m_final = lgb.LGBMRegressor(**{**m_final.get_params(), "n_estimators": max(50, int(best_iter * 1.1))})
            m_final.fit(X_all_mat, y_all)
        test_preds_all = np.clip(_predict_gbdt(backend, m_final, X_test_mat), 0.0, None)
    else:
        y_all_res = y_all - tr_labeled["km_driven"].astype(float)
        m_final = _fit_gbdt(backend, X_all_mat, y_all_res, None, None, seed=SEED)
        if best_iter and backend == "lightgbm":
            import lightgbm as lgb
            m_final = lgb.LGBMRegressor(**{**m_final.get_params(), "n_estimators": max(50, int(best_iter * 1.1))})
            m_final.fit(X_all_mat, y_all_res)
        test_preds_all = np.clip(te_feat["km_driven"].to_numpy(dtype=float) + _predict_gbdt(backend, m_final, X_test_mat), 0.0, None)

    te_feat["pred_next_hour_km"] = test_preds_all

    # 5. Build and strictly validate submission.csv against sample_submission.csv
    sample_sub = pd.read_csv(sample_submission_path, dtype={"row_id": str})
    pred_lookup = te_feat.loc[te_feat["to_predict"] == 1, ["row_id", "pred_next_hour_km"]].copy()
    pred_lookup["row_id"] = pred_lookup["row_id"].astype(str).str.strip()
    pred_lookup = pred_lookup.drop_duplicates(subset=["row_id"], keep="first")

    sample_ids = sample_sub[["row_id"]].copy()
    sample_ids["row_id"] = sample_ids["row_id"].astype(str).str.strip()
    sub = sample_ids.merge(pred_lookup, on="row_id", how="left")
    sub = sub.rename(columns={"pred_next_hour_km": "next_hour_km"})

    # Validate submission contract
    assert list(sub.columns) == ["row_id", "next_hour_km"], f"Bad columns: {sub.columns}"
    assert len(sub) == len(sample_sub), f"Row count mismatch: {len(sub)} vs {len(sample_sub)}"
    assert sub["next_hour_km"].notna().all(), f"Found {sub['next_hour_km'].isna().sum()} NaN predictions!"
    assert np.isfinite(sub["next_hour_km"].to_numpy(dtype=float)).all(), "Found non-finite predictions!"
    assert (sub["next_hour_km"] >= 0).all(), "Found negative predictions!"

    sub_path = output_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[model] Saved validated submission: {sub_path} ({len(sub):,} rows, mean={sub['next_hour_km'].mean():.2f}, median={sub['next_hour_km'].median():.2f})")

    summary = {
        "split_note": split_note,
        "backend": backend,
        "n_features": len(feature_cols),
        "features": feature_cols,
        "excluded_lying_cols": lying_cols,
        "leakage_check": leak_check,
        "validation_results": results_table,
        "winner": winner_key,
        "winner_val_mae": round(winner_mae, 4),
        "baseline_val_mae": round(mae_base, 4),
        "beats_baseline": bool(winner_mae < mae_base),
        "breakdowns": breakdowns,
        "top_distribution_shifts": dist_shift[:8],
        "submission_rows": int(len(sub)),
        "submission_mean": round(float(sub["next_hour_km"].mean()), 3),
        "submission_median": round(float(sub["next_hour_km"].median()), 3),
        "submission_min": round(float(sub["next_hour_km"].min()), 3),
        "submission_max": round(float(sub["next_hour_km"].max()), 3),
    }
    (output_dir / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown summary
    md = [
        "# Mission 4 — Modeling & Validation Summary",
        "",
        f"- **Split:** {split_note}",
        f"- **GBDT backend:** `{backend}`",
        f"- **Features used:** {len(feature_cols)} (excluded lying columns: `{lying_cols}`)",
        f"- **Truncation leakage check:** PASSED (`{leak_check['n_checks']}` shifts × `{leak_check['n_features_checked']}` numeric features)",
        f"- **Winning model:** `{winner_key}` (val MAE = `{winner_mae:.4f}` vs baseline `{mae_base:.4f}`)",
        "",
        "## Validation Results",
        "",
        "| model | val MAE | delta vs baseline |",
        "|---|---:|---:|",
    ]
    for r in results_table:
        md.append(f"| {r['model']} | {r['val_mae']:.4f} | {r['delta_vs_baseline']:+.4f} |")

    md.extend([
        "",
        "## Validation MAE by Day (Winner vs Baseline)",
        "",
        "| date | winner MAE | baseline MAE |",
        "|---|---:|---:|",
    ])
    for r in breakdowns["by_day"]:
        md.append(f"| {r['date']} | {r['abs_err']:.3f} | {r['base_err']:.3f} |")

    md.extend([
        "",
        "## Top Train-vs-Test Feature Shifts (Diagnostic Only)",
        "",
        "| feature | train mean | test mean | SMD | KS stat |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in dist_shift[:8]:
        md.append(f"| `{r['feature']}` | {r['train_mean']} | {r['test_mean']} | {r['smd']} | {r['ks_stat']} |")

    md.extend([
        "",
        "## Submission Verification",
        f"- File: `{sub_path}`",
        f"- Rows: `{len(sub):,}` (matches `sample_submission.csv`)",
        f"- NaNs: `0`, negatives: `0`, min/median/max: `{summary['submission_min']}` / `{summary['submission_median']}` / `{summary['submission_max']}`",
    ])

    (output_dir / "model_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"summary": summary, "submission": sub}
