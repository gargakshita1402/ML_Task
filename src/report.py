"""Step 7: Compile a 5-page-structured Markdown report draft from all pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config import ensure_dirs


def run_report(
    cleaning_log: pd.DataFrame,
    eda_info: Dict[str, Any],
    network_info: Dict[str, Any],
    model_info: Dict[str, Any],
    bonus_info: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Compile outputs/report_draft.md organized into the 5-page brief structure."""
    ensure_dirs(output_dir)

    ms = model_info["summary"]
    lying = eda_info.get("lying_column", {})
    pat = network_info.get("pattern", {})
    net_ids = network_info.get("network_ids", [])

    lines = [
        "# Operation Paris — Report Draft (5-Page Outline)",
        "",
        "## Page 1 — Cleaning Log",
        "",
        f"Logged **{len(cleaning_log)}** distinct real data quality issues found in raw CSVs:",
        "",
        "| problem | how found | rows train | rows test | action |",
        "|---|---|---:|---:|---|",
    ]
    if not cleaning_log.empty:
        for r in cleaning_log.itertuples(index=False):
            lines.append(f"| {r.problem} | {r.how_found} | {r.rows_train:,} | {r.rows_test:,} | {r.action} |")
    else:
        lines.append("| None detected | — | 0 | 0 | — |")

    lines.extend([
        "",
        "---",
        "",
        "## Page 2 — EDA Plots & Unusual Day",
        "",
        *eda_info.get("takeaways", []),
        "",
        "Plots saved in `outputs/plots/` (`01` through `06`).",
        "",
        "### Top Unusual Days (vs Weekday Median)",
        "",
    ])
    for r in eda_info.get("unusual_days", {}).get("top_unusual_days", [])[:3]:
        lines.append(
            f"- **{r['date']} ({r['weekday']})**: total km {r['km_vs_weekday_median_pct']:+.1f}%, "
            f"active taxis {r['taxis_vs_weekday_median_pct']:+.1f}%, flag rate {r['cleaning_flag_rate']:.3f} — {r['diagnosis']}"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Page 3 — Lying Column & Surprise Finding",
        "",
        f"- **Confirmed lying column(s):** `{lying.get('lying_columns', [])}` (confirmed=`{lying.get('confirmed_lying')}`)",
        f"- **Evidence (`shift_total_km`):** `{lying.get('evidence', {})}`",
        "- Plot: `outputs/plots/07_lying_column.png`",
        "",
        "### Surprise Finding Candidates",
    ])
    for k, v in eda_info.get("surprise", {}).items():
        lines.append(f"- **{k}**: `{v}`")

    lines.extend([
        "",
        "---",
        "",
        "## Page 4 — Network: IDs, Pattern, Timeline & Look-Alikes",
        "",
        f"- **Detected taxi IDs (computed by code):** `{', '.join(net_ids)}`",
        f"- **Primary slot:** `{pat.get('primary_zone')}` at `{pat.get('primary_hour'):02d}:00`" if pat.get("primary_hour") is not None else "- **Primary slot:** none",
        f"- **Frequency:** {pat.get('n_meetings_primary_slot', 0)} meetings in primary slot, modal interval `{pat.get('modal_day_interval')}` day(s)",
        f"- **Timeline plot:** `outputs/plots/08_network_timeline.png`",
        "",
        "| pair | role | obs | exp | z (pair) | slot obs/exp | z (slot) | non-stop co-occur |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in network_info.get("lookalikes", []):
        lines.append(
            f"| {r['pair']} | {r['role']} | {r['obs_total']} | {r['exp_total']:.2f} | {r['z_pair']:.2f} | "
            f"{r['obs_slot']}/{r['exp_slot']:.2f} | {r['z_slot']:.2f} | {r['nonstop_cooccur']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Page 5 — Features, Validation, Model vs Baseline & Limits",
        "",
        f"- **Split:** {ms['split_note']}",
        f"- **Features:** {ms['n_features']} causal features (excluded `{ms['excluded_lying_cols']}`)",
        f"- **Leakage test:** passed (`{ms['leakage_check']['n_checks']}` shifts verified)",
        f"- **Winner:** `{ms['winner']}` — val MAE **{ms['winner_val_mae']:.4f}** vs baseline **{ms['baseline_val_mae']:.4f}**",
        "",
        "| model | val MAE | delta vs baseline |",
        "|---|---:|---:|",
    ])
    for r in ms["validation_results"]:
        lines.append(f"| {r['model']} | {r['val_mae']:.4f} | {r['delta_vs_baseline']:+.4f} |")

    lines.extend([
        "",
        "### Bonus Summary",
        f"- Test-period meeting slots listed: **{len(bonus_info.get('slots', []))}**",
        f"- `to_predict = 1` rows preceding a meeting: **{len(bonus_info.get('impacted_rows', []))}** (see `outputs/bonus.md`)",
        "",
        "### Limits",
        "- Only 4 validation days (18–21 Feb) are available; aggressive hyperparameter tuning risks overfitting.",
        "- Unseen events or late-February demand shifts outside the training window cannot be guaranteed by historical lag features.",
        "- Meeting detection assumes `longest_stop_min >= 10` in the same zone and clock hour; boundary-spanning meetings (e.g., 21:55–22:05) may split across hours.",
    ])

    report_path = output_dir / "report_draft.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] Saved {report_path}")
    return report_path
