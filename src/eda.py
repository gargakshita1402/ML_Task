"""Step 3 (Mission 2): Exploratory Data Analysis, unusual day detection, and lying-column proof."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .config import ensure_dirs

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _compute_shift_position(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["shift_id", "timestamp"], kind="mergesort").copy()
    out["shift_km_so_far"] = out.groupby("shift_id")["km_driven"].cumsum()
    out["shift_pos"] = out.groupby("shift_id").cumcount()
    out["shift_len"] = out.groupby("shift_id")["km_driven"].transform("size")
    out["is_last_row"] = out["shift_pos"] == (out["shift_len"] - 1)
    return out


def _test_lying_column(train: pd.DataFrame, test: pd.DataFrame, plots_dir: Path) -> Dict[str, Any]:
    """Test shift_total_km (and scan other numeric columns if unconfirmed) for train/test leakage."""
    tr = _compute_shift_position(train)
    te = _compute_shift_position(test)

    verdict: Dict[str, Any] = {
        "suspect": "shift_total_km",
        "confirmed_lying": False,
        "lying_columns": [],
        "evidence": {},
        "fallback_scan": [],
    }

    def analyze_col(col: str) -> Dict[str, Any]:
        stats: Dict[str, Any] = {"column": col}
        for split_name, d in (("train", tr), ("test", te)):
            if col not in d.columns:
                continue
            valid = d[d["shift_len"] >= 2].copy()
            if valid.empty:
                continue
            # Check constancy within shifts
            nuniq = valid.groupby("shift_id")[col].nunique(dropna=True)
            frac_const = float((nuniq <= 1).mean()) if len(nuniq) else 0.0
            stats[f"{split_name}_frac_constant_in_shift"] = round(frac_const, 4)

            if col == "shift_total_km":
                denom = valid["shift_km_so_far"].replace(0, np.nan)
                ratio = (valid[col] / denom).replace([np.inf, -np.inf], np.nan)
                earlier = ratio[~valid["is_last_row"]].dropna()
                last = ratio[valid["is_last_row"]].dropna()
                stats[f"{split_name}_earlier_ratio_median"] = round(float(earlier.median()), 4) if len(earlier) else None
                stats[f"{split_name}_earlier_ratio_mean"] = round(float(earlier.mean()), 4) if len(earlier) else None
                stats[f"{split_name}_last_ratio_median"] = round(float(last.median()), 4) if len(last) else None
            else:
                earlier = valid.loc[~valid["is_last_row"], col].dropna()
                last = valid.loc[valid["is_last_row"], col].dropna()
                stats[f"{split_name}_earlier_median"] = round(float(earlier.median()), 4) if len(earlier) else None
                stats[f"{split_name}_last_median"] = round(float(last.median()), 4) if len(last) else None
        return stats

    if "shift_total_km" in tr.columns and "shift_total_km" in te.columns:
        st = analyze_col("shift_total_km")
        verdict["evidence"] = st

        tr_early = st.get("train_earlier_ratio_median")
        te_early = st.get("test_earlier_ratio_median")
        tr_const = st.get("train_frac_constant_in_shift", 0.0)
        te_const = st.get("test_frac_constant_in_shift", 0.0)

        # Confirmed lying if train earlier rows look into the future (>1.15x cumulative) OR
        # train is strongly constant within shift while test differs meaningfully
        if (
            (tr_early is not None and te_early is not None and tr_early > 1.15 and abs(tr_early - te_early) > 0.15)
            or (tr_const > 0.70 and (tr_const - te_const) > 0.25)
        ):
            verdict["confirmed_lying"] = True
            verdict["lying_columns"] = ["shift_total_km"]

        # Plot 7: shift_total_km / shift_km_so_far on earlier vs last rows, train vs test
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
        for ax, split_name, d, color in (
            (axes[0], "Train", tr, "#1f77b4"),
            (axes[1], "Test", te, "#d62728"),
        ):
            sub = d[d["shift_len"] >= 2].copy()
            ratio = (sub["shift_total_km"] / sub["shift_km_so_far"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            ratio = ratio.clip(lower=0, upper=10)
            earlier = ratio[~sub["is_last_row"]].dropna()
            last = ratio[sub["is_last_row"]].dropna()
            ax.boxplot(
                [earlier.to_numpy(), last.to_numpy()],
                tick_labels=["Earlier rows", "Last row"],
                showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor=color, alpha=0.55),
                medianprops=dict(color="black", linewidth=1.8),
            )
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="ratio = 1.0 (cumulative)")
            e_med = float(earlier.median()) if len(earlier) else np.nan
            l_med = float(last.median()) if len(last) else np.nan
            ax.set_title(f"{split_name}: earlier med={e_med:.2f}, last med={l_med:.2f}")
            ax.set_ylabel("shift_total_km / shift_km_so_far")
            ax.legend(loc="upper right", fontsize=8)

        status = "CONFIRMED LEAK" if verdict["confirmed_lying"] else "NOT CONFIRMED"
        fig.suptitle(f"Plot 7 — Lying-Column Check: shift_total_km ({status})", fontweight="bold")
        fig.text(
            0.5, 0.01,
            "Takeaway: Compare train vs test earlier-row ratios; values > 1.0 indicate future shift km leaking into shift_total_km.",
            ha="center", fontsize=9, style="italic",
        )
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.savefig(plots_dir / "07_lying_column.png")
        plt.close(fig)

    # Fallback scan across all numeric columns if shift_total_km wasn't confirmed
    if not verdict["confirmed_lying"]:
        cand_cols = [
            c for c in tr.columns
            if c in te.columns
            and pd.api.types.is_numeric_dtype(tr[c])
            and not c.startswith("was_")
            and c not in {"row_id", "next_hour_km", "next_hour_km_raw", "to_predict", "shift_pos", "shift_len", "is_last_row", "is_partial_hour", "shift_km_so_far"}
        ]
        for col in cand_cols:
            st = analyze_col(col)
            tr_c = st.get("train_frac_constant_in_shift", 0.0)
            te_c = st.get("test_frac_constant_in_shift", 0.0)
            tr_e = st.get("train_earlier_median")
            te_e = st.get("test_earlier_median")
            shift_gap = abs(tr_c - te_c)
            med_ratio = (abs(tr_e - te_e) / max(abs(te_e), 1e-6)) if (tr_e is not None and te_e is not None) else 0.0
            st["constancy_gap"] = round(shift_gap, 4)
            st["earlier_med_rel_gap"] = round(med_ratio, 4)
            verdict["fallback_scan"].append(st)
            if shift_gap > 0.25 or med_ratio > 0.35:
                verdict["lying_columns"].append(col)
        verdict["fallback_scan"].sort(key=lambda x: (x["constancy_gap"], x["earlier_med_rel_gap"]), reverse=True)
        if verdict["lying_columns"]:
            verdict["confirmed_lying"] = True

    return verdict


def _detect_unusual_days(combined: pd.DataFrame) -> Dict[str, Any]:
    """Compare each day against the median for the same weekday, excluding partial edge days."""
    d = combined.copy()
    d["date"] = d["timestamp"].dt.normalize()
    d["weekday"] = d["timestamp"].dt.dayofweek

    flag_cols = [c for c in d.columns if c.startswith("was_")]
    agg_dict: Dict[str, Any] = {
        "n_rows": ("taxi_id", "size"),
        "active_taxis": ("taxi_id", "nunique"),
        "total_km": ("km_driven", "sum"),
        "mean_km": ("km_driven", "mean"),
        "n_hours_covered": ("timestamp", lambda s: s.dt.hour.nunique()),
    }
    if "idle_min" in d.columns:
        agg_dict["mean_idle"] = ("idle_min", "mean")
    if "active_min" in d.columns:
        agg_dict["mean_active"] = ("active_min", "mean")
    if "avg_speed" in d.columns:
        agg_dict["mean_speed"] = ("avg_speed", "mean")
    if flag_cols:
        d["any_clean_flag"] = d[flag_cols].max(axis=1)
        agg_dict["flag_rate"] = ("any_clean_flag", "mean")

    daily = d.groupby("date").agg(**agg_dict).reset_index()
    daily["weekday"] = daily["date"].dt.dayofweek
    daily["weekday_name"] = daily["weekday"].map(lambda w: WEEKDAY_NAMES[w])
    daily["is_edge_partial"] = daily["n_hours_covered"] < 20

    # Compare non-edge days against weekday median
    full_days = daily[~daily["is_edge_partial"]].copy()
    if full_days.empty:
        return {"top_unusual_days": [], "note": "No full 20+ hour days found."}

    wd_med_km = full_days.groupby("weekday")["total_km"].median()
    wd_med_taxis = full_days.groupby("weekday")["active_taxis"].median()
    wd_med_mean_km = full_days.groupby("weekday")["mean_km"].median()

    full_days["km_vs_wd_pct"] = (full_days["total_km"] / full_days["weekday"].map(wd_med_km) - 1.0) * 100.0
    full_days["taxis_vs_wd_pct"] = (full_days["active_taxis"] / full_days["weekday"].map(wd_med_taxis) - 1.0) * 100.0
    full_days["mean_km_vs_wd_pct"] = (full_days["mean_km"] / full_days["weekday"].map(wd_med_mean_km) - 1.0) * 100.0
    full_days["anomaly_score"] = full_days["km_vs_wd_pct"].abs() + full_days["taxis_vs_wd_pct"].abs()

    med_flag = float(full_days["flag_rate"].median()) if "flag_rate" in full_days.columns else 0.0
    top = full_days.sort_values("anomaly_score", ascending=False).head(5)

    records = []
    for _, r in top.iterrows():
        flag_r = float(r["flag_rate"]) if "flag_rate" in r else 0.0
        broken_hint = flag_r > max(0.15, med_flag * 2.0)
        diagnosis = (
            "possible broken data (elevated cleaning flag rate)"
            if broken_hint
            else "likely real event / demand shift (consistent across taxis & low flag rate)"
        )
        records.append({
            "date": str(r["date"].date()),
            "weekday": r["weekday_name"],
            "active_taxis": int(r["active_taxis"]),
            "total_km": round(float(r["total_km"]), 1),
            "km_vs_weekday_median_pct": round(float(r["km_vs_wd_pct"]), 1),
            "taxis_vs_weekday_median_pct": round(float(r["taxis_vs_wd_pct"]), 1),
            "mean_km_vs_weekday_median_pct": round(float(r["mean_km_vs_wd_pct"]), 1),
            "cleaning_flag_rate": round(flag_r, 4),
            "diagnosis": diagnosis,
        })

    return {
        "n_edge_partial_days_excluded": int(daily["is_edge_partial"].sum()),
        "top_unusual_days": records,
    }


def _find_surprise(train: pd.DataFrame) -> Dict[str, Any]:
    """Automatically surface notable behavioral surprises (zone role shift & km vs active_min divergence)."""
    d = train.copy()
    d["hour"] = d["timestamp"].dt.hour
    d["is_night"] = (d["hour"] >= 22) | (d["hour"] < 5)

    surprise: Dict[str, Any] = {}
    if "zone" in d.columns:
        shares = d.groupby(["is_night", "zone"]).size().unstack(fill_value=0)
        if True in shares.index and False in shares.index:
            day_share = shares.loc[False] / max(shares.loc[False].sum(), 1)
            night_share = shares.loc[True] / max(shares.loc[True].sum(), 1)
            diff = (night_share - day_share).sort_values(ascending=False)
            top_z = diff.index[0]
            surprise["biggest_night_zone_shift"] = {
                "zone": str(top_z),
                "day_share_pct": round(float(day_share[top_z] * 100), 2),
                "night_share_pct": round(float(night_share[top_z] * 100), 2),
                "delta_pp": round(float(diff.iloc[0] * 100), 2),
            }

    if "active_min" in d.columns:
        hr = d.groupby("hour").agg(mean_km=("km_driven", "mean"), mean_active=("active_min", "mean"))
        hr["km_per_active_hr"] = hr["mean_km"] / (hr["mean_active"].clip(lower=1) / 60.0)
        if len(hr):
            slow_h = int(hr["km_per_active_hr"].idxmin())
            fast_h = int(hr["km_per_active_hr"].idxmax())
            surprise["slowest_vs_fastest_hour"] = {
                "slowest_hour": slow_h,
                "slowest_km_per_active_hr": round(float(hr.loc[slow_h, "km_per_active_hr"]), 2),
                "fastest_hour": fast_h,
                "fastest_km_per_active_hr": round(float(hr.loc[fast_h, "km_per_active_hr"]), 2),
            }
    return surprise


def run_eda(train: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> Dict[str, Any]:
    """Generate all 7 EDA plots, unusual day report, lying-column proof, and eda_summary.md."""
    plots_dir = output_dir / "plots"
    ensure_dirs(output_dir, plots_dir)

    tr = train.copy()
    te = test.copy()
    tr["timestamp"] = pd.to_datetime(tr["timestamp"])
    te["timestamp"] = pd.to_datetime(te["timestamp"])
    tr["hour"] = tr["timestamp"].dt.hour
    tr["weekday"] = tr["timestamp"].dt.dayofweek
    tr["is_weekend"] = tr["weekday"] >= 5

    combined = pd.concat(
        [tr.assign(split="train"), te.assign(split="test")],
        ignore_index=True,
    )
    train_end_date = tr["timestamp"].max()

    takeaways: List[str] = []

    # Plot 1: Active taxis by hour of day, weekday vs weekend
    fig, ax = plt.subplots(figsize=(9, 4.5))
    wk = tr.groupby(["is_weekend", "timestamp"])["taxi_id"].nunique().reset_index()
    wk["hour"] = wk["timestamp"].dt.hour
    wk_mean = wk.groupby(["is_weekend", "hour"])["taxi_id"].mean().unstack(0)
    if False in wk_mean.columns:
        ax.plot(wk_mean.index, wk_mean[False], marker="o", linewidth=2, label="Weekday (Mon–Fri)")
    if True in wk_mean.columns:
        ax.plot(wk_mean.index, wk_mean[True], marker="s", linewidth=2, label="Weekend (Sat–Sun)")
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day (Paris local time)")
    ax.set_ylabel("Mean active taxis per hour")
    ax.legend()
    ax.set_title("Plot 1 — Active Taxis by Hour: Weekday vs Weekend", fontweight="bold")
    peak_wk = int(wk_mean[False].idxmax()) if False in wk_mean.columns else 0
    peak_we = int(wk_mean[True].idxmax()) if True in wk_mean.columns else 0
    t1 = f"Weekday activity peaks around {peak_wk:02d}:00 vs {peak_we:02d}:00 on weekends."
    fig.text(0.5, 0.01, f"Takeaway: {t1}", ha="center", fontsize=9, style="italic")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(plots_dir / "01_active_taxis_by_hour.png")
    plt.close(fig)
    takeaways.append(f"1. **Active taxis by hour**: {t1}")

    # Plot 2: Heatmap of weekday x hour: mean km
    piv_km = tr.pivot_table(index="weekday", columns="hour", values="km_driven", aggfunc="mean")
    piv_km = piv_km.reindex(index=range(7), columns=range(24))
    fig, ax = plt.subplots(figsize=(11, 4.3))
    im = ax.imshow(piv_km.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(7))
    ax.set_yticklabels(WEEKDAY_NAMES)
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day")
    ax.set_title("Plot 2 — Mean km_driven by Weekday × Hour (Train)", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Mean km_driven")
    best_cell = np.unravel_index(np.nanargmax(piv_km.to_numpy()), piv_km.shape)
    t2 = f"Highest mean distance occurs on {WEEKDAY_NAMES[best_cell[0]]} at {best_cell[1]:02d}:00 ({piv_km.iloc[best_cell]:.1f} km/h)."
    fig.text(0.5, 0.01, f"Takeaway: {t2}", ha="center", fontsize=9, style="italic")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(plots_dir / "02_weekday_hour_mean_km.png")
    plt.close(fig)
    takeaways.append(f"2. **Weekday × hour mean km**: {t2}")

    # Plot 3: Daily total km and active taxis (mark train/test boundary)
    daily = combined.groupby(combined["timestamp"].dt.normalize()).agg(
        total_km=("km_driven", "sum"),
        active_taxis=("taxi_id", "nunique"),
    ).reset_index().rename(columns={"timestamp": "date"})

    fig, ax1 = plt.subplots(figsize=(11, 4.6))
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l1, = ax1.plot(daily["date"], daily["total_km"], color="#1f77b4", marker="o", linewidth=2, label="Daily total km")
    l2, = ax2.plot(daily["date"], daily["active_taxis"], color="#ff7f0e", marker="s", linestyle="--", linewidth=1.8, label="Active taxis")
    boundary = train_end_date.normalize() + pd.Timedelta(hours=12)
    ax1.axvline(boundary, color="#d62728", linestyle=":", linewidth=2, label="Train / Test boundary")
    ax1.set_ylabel("Daily total km", color="#1f77b4")
    ax2.set_ylabel("Active taxis", color="#ff7f0e")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    lines = [l1, l2, ax1.lines[-1]]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)
    ax1.set_title("Plot 3 — Daily Total km & Active Taxis (Train + Test)", fontweight="bold")
    unusual = _detect_unusual_days(combined)
    if unusual["top_unusual_days"]:
        top_u = unusual["top_unusual_days"][0]
        t3 = f"Most unusual full day: {top_u['date']} ({top_u['weekday']}), total km {top_u['km_vs_weekday_median_pct']:+.1f}% vs weekday median."
    else:
        t3 = "Daily totals track weekday cycles across train and test boundary."
    fig.text(0.5, 0.01, f"Takeaway: {t3}", ha="center", fontsize=9, style="italic")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(plots_dir / "03_daily_km_and_active_taxis.png")
    plt.close(fig)
    takeaways.append(f"3. **Daily total km & active taxis**: {t3}")

    # Plot 4: Heatmap of zone x hour: taxi counts
    if "zone" in tr.columns:
        piv_z = tr.pivot_table(index="zone", columns="hour", values="taxi_id", aggfunc="count", fill_value=0)
        piv_z = piv_z.reindex(columns=range(24), fill_value=0)
        piv_z = piv_z.loc[piv_z.sum(axis=1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(11, max(4.5, 0.35 * len(piv_z))))
        im = ax.imshow(piv_z.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(piv_z.index)))
        ax.set_yticklabels(piv_z.index, fontsize=8)
        ax.set_xticks(range(24))
        ax.set_xlabel("Hour of day")
        ax.set_title("Plot 4 — Taxi Observation Counts by Zone × Hour (Train)", fontweight="bold")
        fig.colorbar(im, ax=ax, label="Row count")
        top_zone = str(piv_z.index[0])
        t4 = f"Busiest zone overall is {top_zone} ({int(piv_z.iloc[0].sum()):,} hourly observations)."
        fig.text(0.5, 0.01, f"Takeaway: {t4}", ha="center", fontsize=9, style="italic")
        plt.tight_layout(rect=[0, 0.03, 1, 1])
        fig.savefig(plots_dir / "04_zone_hour_counts.png")
        plt.close(fig)
        takeaways.append(f"4. **Zone × hour counts**: {t4}")

        # Plot 5: Zone comparison: mean km and mean idle time
        agg_z = tr.groupby("zone").agg(
            mean_km=("km_driven", "mean"),
            mean_idle=("idle_min", "mean") if "idle_min" in tr.columns else ("km_driven", "count"),
        ).sort_values("mean_km", ascending=True)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, max(4.5, 0.34 * len(agg_z))), sharey=True)
        axes[0].barh(agg_z.index, agg_z["mean_km"], color="#1f77b4", alpha=0.85)
        axes[0].set_xlabel("Mean km_driven")
        axes[0].set_title("Mean km per hour")
        axes[1].barh(agg_z.index, agg_z["mean_idle"], color="#2ca02c", alpha=0.85)
        axes[1].set_xlabel("Mean idle_min" if "idle_min" in tr.columns else "Count")
        axes[1].set_title("Mean idle minutes per hour" if "idle_min" in tr.columns else "Row count")
        fig.suptitle("Plot 5 — Zone Comparison: Mean km and Idle Time (Train)", fontweight="bold")
        t5 = f"{agg_z.index[-1]} averages the highest distance ({agg_z['mean_km'].iloc[-1]:.1f} km/h) vs {agg_z.index[0]} ({agg_z['mean_km'].iloc[0]:.1f} km/h)."
        fig.text(0.5, 0.01, f"Takeaway: {t5}", ha="center", fontsize=9, style="italic")
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.savefig(plots_dir / "05_zone_comparison.png")
        plt.close(fig)
        takeaways.append(f"5. **Zone comparison**: {t5}")

    # Plot 6: km_driven against next_hour_km
    if "next_hour_km" in tr.columns:
        valid = tr[["km_driven", "next_hour_km"]].dropna()
        fig, ax = plt.subplots(figsize=(7.2, 5.4))
        hb = ax.hexbin(valid["km_driven"], valid["next_hour_km"], gridsize=40, cmap="Blues", mincnt=1)
        lim = float(max(valid["km_driven"].quantile(0.995), valid["next_hour_km"].quantile(0.995), 10.0))
        ax.plot([0, lim], [0, lim], color="#d62728", linestyle="--", linewidth=1.6, label="y = x (persistence baseline)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Current hour km_driven")
        ax.set_ylabel("Next hour km_driven (target)")
        corr = float(valid["km_driven"].corr(valid["next_hour_km"])) if len(valid) > 1 else np.nan
        base_mae = float((valid["km_driven"] - valid["next_hour_km"]).abs().mean()) if len(valid) else np.nan
        ax.set_title(f"Plot 6 — km_driven vs next_hour_km (r={corr:.3f}, persistence MAE={base_mae:.2f})", fontweight="bold")
        ax.legend(loc="upper left")
        fig.colorbar(hb, ax=ax, label="Count")
        t6 = f"Current and next-hour km correlate at r={corr:.3f} (train-wide persistence MAE {base_mae:.2f} km)."
        fig.text(0.5, 0.01, f"Takeaway: {t6}", ha="center", fontsize=9, style="italic")
        plt.tight_layout(rect=[0, 0.03, 1, 1])
        fig.savefig(plots_dir / "06_km_vs_next_hour_km.png")
        plt.close(fig)
        takeaways.append(f"6. **km_driven vs next_hour_km**: {t6}")

    # Plot 7: Lying-column comparison
    lying_info = _test_lying_column(tr, te, plots_dir)
    if lying_info["confirmed_lying"]:
        t7 = f"Confirmed lying column(s): {', '.join(lying_info['lying_columns'])} — excluded from model features."
    else:
        t7 = "shift_total_km did not show train-vs-test future leakage; check fallback scan in eda_summary.md."
    takeaways.append(f"7. **Lying-column test**: {t7}")

    surprise = _find_surprise(tr)

    summary = {
        "takeaways": takeaways,
        "unusual_days": unusual,
        "lying_column": lying_info,
        "surprise": surprise,
    }
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Mission 2 — EDA Summary",
        "",
        "## Plot Takeaways",
        *takeaways,
        "",
        "## Unusual Day Analysis (vs Weekday Median, Partial Edge Days Excluded)",
        "",
    ]
    if unusual["top_unusual_days"]:
        md_lines.append("| date | weekday | active taxis | total km | km vs wd med | taxis vs wd med | flag rate | diagnosis |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for r in unusual["top_unusual_days"]:
            md_lines.append(
                f"| {r['date']} | {r['weekday']} | {r['active_taxis']} | {r['total_km']} | "
                f"{r['km_vs_weekday_median_pct']:+.1f}% | {r['taxis_vs_weekday_median_pct']:+.1f}% | "
                f"{r['cleaning_flag_rate']:.3f} | {r['diagnosis']} |"
            )

    md_lines.extend([
        "",
        "## Lying-Column Verdict",
        f"- **Confirmed lying**: `{lying_info['confirmed_lying']}`",
        f"- **Excluded column(s)**: `{lying_info['lying_columns']}`",
        f"- **Evidence (`shift_total_km`)**: `{json.dumps(lying_info['evidence'])}`",
    ])
    if surprise:
        md_lines.extend(["", "## Surprise Finding Candidates"])
        for k, v in surprise.items():
            md_lines.append(f"- **{k}**: `{json.dumps(v)}`")

    (output_dir / "eda_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eda] Saved plots to {plots_dir} and summary to {output_dir / 'eda_summary.md'}")
    print(f"[eda] Lying column confirmed: {lying_info['confirmed_lying']} ({lying_info['lying_columns']})")
    return summary
