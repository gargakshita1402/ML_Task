"""Step 6 (Bonus): Call the next test-period meetings and affected to_predict=1 row_ids."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import MEETING_STOP_MIN, ensure_dirs


def _generate_expected_dates(
    pattern: Dict[str, Any],
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> List[pd.Timestamp]:
    """Generate expected meeting dates in [test_start, test_end] from the training pattern."""
    if not pattern:
        return []
    modal_gap = pattern.get("modal_day_interval")
    gap_share = float(pattern.get("modal_interval_share", 0.0))
    wd_share = float(pattern.get("top_weekday_share", 0.0))
    top_wd = pattern.get("top_weekday_num")
    last_meet = pattern.get("last_meeting")

    dates: List[pd.Timestamp] = []
    if modal_gap is not None and modal_gap >= 1 and last_meet and gap_share >= 0.45:
        cur = pd.Timestamp(last_meet).normalize() + pd.Timedelta(days=int(modal_gap))
        while cur < test_start.normalize():
            cur += pd.Timedelta(days=int(modal_gap))
        while cur <= test_end.normalize():
            dates.append(cur)
            cur += pd.Timedelta(days=int(modal_gap))
    elif top_wd is not None and wd_share >= 0.55:
        cur = test_start.normalize()
        while cur <= test_end.normalize():
            if cur.dayofweek == int(top_wd):
                dates.append(cur)
            cur += pd.Timedelta(days=1)
    elif last_meet:
        # Fallback: project daily or weekly based on distinct_days density
        step = max(1, int(round(modal_gap))) if modal_gap else 7
        cur = pd.Timestamp(last_meet).normalize() + pd.Timedelta(days=step)
        while cur <= test_end.normalize():
            if cur >= test_start.normalize():
                dates.append(cur)
            cur += pd.Timedelta(days=step)
    return dates


def run_bonus(
    test: pd.DataFrame,
    network_info: Dict[str, Any],
    submission_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Any]:
    """Generate outputs/bonus.md from frozen model predictions & train-only network pattern."""
    ensure_dirs(output_dir)

    network_ids = list(network_info.get("network_ids", []))
    pattern = network_info.get("pattern", {})
    net_set = set(network_ids)

    te = test.copy()
    te["timestamp"] = pd.to_datetime(te["timestamp"])
    te["date"] = te["timestamp"].dt.normalize()
    te["hour"] = te["timestamp"].dt.hour

    test_start = te["timestamp"].min().normalize()
    test_end = te["timestamp"].max().normalize()

    pz = pattern.get("primary_zone")
    ph = pattern.get("primary_hour")

    # Part 1: Expected slots table
    expected_dates = _generate_expected_dates(pattern, test_start, test_end)
    slot_rows: List[Dict[str, Any]] = []
    expected_ts_set = set()

    for d in expected_dates:
        ts = d + pd.Timedelta(hours=int(ph)) if ph is not None else d
        expected_ts_set.add(ts)
        sub = te[(te["timestamp"] == ts) & (te["taxi_id"].isin(net_set))]
        present_ids = sorted(sub["taxi_id"].unique().tolist())
        waiting_ids = sorted(
            sub.loc[(sub["zone"] == pz) & (sub["longest_stop_min"] >= MEETING_STOP_MIN), "taxi_id"].unique().tolist()
        ) if pz is not None else []

        if len(waiting_ids) >= 2:
            status = "Observed"
            evidence = f"Both present in {pz} with longest_stop_min >= {MEETING_STOP_MIN:.0f}"
        elif len(waiting_ids) == 1:
            miss = [x for x in network_ids if x not in waiting_ids]
            status = "Partly observed"
            evidence = f"{', '.join(waiting_ids)} waiting in {pz}; {', '.join(miss)} missing/cutoff or not stopped"
        elif len(present_ids) >= 1:
            status = "Partly observed"
            details = "; ".join(
                f"{r.taxi_id} in {r.zone} (stop={r.longest_stop_min:.1f}m)"
                for r in sub.itertuples(index=False)
            )
            evidence = f"Present without full match: {details}"
        else:
            status = "Inferred"
            evidence = f"Hidden by cut-off / absent rows; projected from train pattern ({pz} @ {int(ph):02d}:00, interval={pattern.get('modal_day_interval')}d)"

        slot_rows.append({
            "date": str(d.date()),
            "hour": f"{int(ph):02d}:00" if ph is not None else "n/a",
            "zone": str(pz) if pz is not None else "n/a",
            "taxi_ids": ", ".join(waiting_ids if len(waiting_ids) >= 2 else network_ids),
            "status": status,
            "evidence": evidence,
        })

    # Also search ALL other hours & zones in test for network taxis meeting (pattern shift check)
    net_wait = te[(te["taxi_id"].isin(net_set)) & (te["longest_stop_min"] >= MEETING_STOP_MIN)].copy()
    shifted_meetings: List[Dict[str, Any]] = []
    if not net_wait.empty:
        m = net_wait.merge(net_wait, on=["timestamp", "zone"], suffixes=("_a", "_b"))
        m = m[m["taxi_id_a"] < m["taxi_id_b"]]
        for r in m.itertuples(index=False):
            ts = pd.Timestamp(r.timestamp)
            if ts in expected_ts_set and str(r.zone) == str(pz):
                continue
            shifted_meetings.append({
                "date": str(ts.date()),
                "hour": f"{ts.hour:02d}:00",
                "zone": str(r.zone),
                "taxi_ids": f"{r.taxi_id_a}, {r.taxi_id_b}",
                "status": "Observed (shifted slot)",
                "evidence": f"Unexpected meeting outside primary slot ({pz} @ {int(ph):02d}:00)" if ph is not None else "Observed in test",
            })

    all_slots = sorted(slot_rows + shifted_meetings, key=lambda x: (x["date"], x["hour"]))

    # Part 2: to_predict = 1 rows where taxi is in network & timestamp + 1 hour is a meeting slot
    meeting_ts_all = set(expected_ts_set)
    for sm in shifted_meetings:
        h_int = int(sm["hour"].split(":")[0])
        meeting_ts_all.add(pd.Timestamp(sm["date"]) + pd.Timedelta(hours=h_int))

    pred_map = {}
    if submission_df is not None and not submission_df.empty:
        pred_map = dict(zip(submission_df["row_id"].astype(str), submission_df["next_hour_km"]))

    to_pred = te[te["to_predict"] == 1].copy() if "to_predict" in te.columns else te.iloc[0:0].copy()
    to_pred["next_ts"] = to_pred["timestamp"] + pd.Timedelta(hours=1)
    impacted = to_pred[
        to_pred["taxi_id"].isin(net_set) & to_pred["next_ts"].isin(meeting_ts_all)
    ].sort_values(["timestamp", "taxi_id"])

    meet_km_med = pattern.get("meeting_km_median")
    non_meet_km_med = pattern.get("non_meeting_km_median")
    impacted_rows = []
    for r in impacted.itertuples(index=False):
        rid = str(r.row_id)
        pred_val = pred_map.get(rid, np.nan)
        why = (
            f"Taxi `{r.taxi_id}` has `timestamp + 1h` = `{pd.Timestamp(r.next_ts)}` (expected meeting in `{pz}`). "
            f"In training meeting hours, network taxis had median km_driven = `{meet_km_med}` km "
            f"(vs `{non_meet_km_med}` km outside meetings)."
        )
        impacted_rows.append({
            "row_id": rid,
            "taxi_id": str(r.taxi_id),
            "timestamp": str(r.timestamp),
            "next_ts": str(r.next_ts),
            "prediction": round(float(pred_val), 3) if pd.notna(pred_val) else None,
            "why": why,
        })

    # Write outputs/bonus.md
    lines = [
        "# Bonus — Test-Period Meetings & Affected `row_id`s",
        "",
        f"- **Network IDs (from train):** `{', '.join(network_ids)}`",
        f"- **Training pattern:** zone=`{pz}`, hour=`{int(ph):02d}:00`" if ph is not None else "- **Training pattern:** not detected",
        f"- **Test window:** `{test_start.date()}` to `{test_end.date()}`",
        "",
        "## Part 1: Meeting Table",
        "",
        "| date | hour | zone | taxi IDs | status | evidence |",
        "|---|---|---|---|---|---|",
    ]
    if all_slots:
        for s in all_slots:
            lines.append(
                f"| {s['date']} | {s['hour']} | {s['zone']} | {s['taxi_ids']} | {s['status']} | {s['evidence']} |"
            )
    else:
        lines.append("| — | — | — | — | None | No expected or observed network meetings in test window |")

    lines.extend([
        "",
        "## Part 2: `to_predict = 1` Rows Preceding a Network Meeting",
        "",
    ])
    if impacted_rows:
        lines.append("| row_id | taxi_id | current timestamp | next hour (meeting) | model prediction (km) | why |")
        lines.append("|---|---|---|---|---:|---|")
        for r in impacted_rows:
            lines.append(
                f"| `{r['row_id']}` | `{r['taxi_id']}` | {r['timestamp']} | {r['next_ts']} | "
                f"{r['prediction']} | {r['why']} |"
            )
    else:
        lines.append("No `to_predict = 1` rows fell 1 hour before an expected or observed network meeting.")

    bonus_path = output_dir / "bonus.md"
    bonus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[bonus] Saved {bonus_path} ({len(all_slots)} slots, {len(impacted_rows)} impacted row_ids)")
    return {"slots": all_slots, "impacted_rows": impacted_rows}
