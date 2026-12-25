"""Step 4 (Mission 3): Network (Ghost + Contact) detection via permutation test & look-alike audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .config import DEFAULT_N_SHUFFLES, MEETING_STOP_MIN, SEED, TOP_LOOKALIKES, ensure_dirs

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _build_meeting_events(df: pd.DataFrame, stop_thr: float = MEETING_STOP_MIN) -> pd.DataFrame:
    """Self-join waiting rows on (timestamp, zone), keeping each unordered pair once."""
    if not {"taxi_id", "timestamp", "zone", "longest_stop_min"}.issubset(df.columns):
        return pd.DataFrame(columns=["timestamp", "zone", "taxi_a", "taxi_b", "hour", "weekday", "date"])

    wait = df.loc[df["longest_stop_min"] >= stop_thr, ["timestamp", "zone", "taxi_id"]].dropna()
    wait = wait.drop_duplicates(subset=["timestamp", "zone", "taxi_id"])
    merged = wait.merge(wait, on=["timestamp", "zone"], suffixes=("_a", "_b"))
    merged = merged[merged["taxi_id_a"] < merged["taxi_id_b"]].copy()
    merged = merged.rename(columns={"taxi_id_a": "taxi_a", "taxi_id_b": "taxi_b"})
    merged["timestamp"] = pd.to_datetime(merged["timestamp"])
    merged["hour"] = merged["timestamp"].dt.hour
    merged["weekday"] = merged["timestamp"].dt.dayofweek
    merged["date"] = merged["timestamp"].dt.normalize()
    return merged.reset_index(drop=True)


def _compute_regularity(sub: pd.DataFrame) -> Dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {}
    z_vc = sub["zone"].value_counts()
    h_vc = sub["hour"].value_counts()
    w_vc = sub["weekday"].value_counts()
    days = sorted(sub["date"].dt.normalize().unique())
    if len(days) >= 2:
        gaps = np.diff([pd.Timestamp(d).toordinal() for d in days])
        gap_cnt = Counter(int(g) for g in gaps)
        modal_gap, modal_gap_n = gap_cnt.most_common(1)[0]
        modal_gap_share = modal_gap_n / len(gaps)
    else:
        modal_gap, modal_gap_share = None, 0.0

    return {
        "distinct_days": int(len(days)),
        "first_meeting": str(pd.Timestamp(days[0]).date()),
        "last_meeting": str(pd.Timestamp(days[-1]).date()),
        "top_zone": str(z_vc.index[0]),
        "top_zone_share": round(float(z_vc.iloc[0] / n), 4),
        "top_hour": int(h_vc.index[0]),
        "top_hour_share": round(float(h_vc.iloc[0] / n), 4),
        "top_weekday": WEEKDAY_NAMES[int(w_vc.index[0])],
        "top_weekday_num": int(w_vc.index[0]),
        "top_weekday_share": round(float(w_vc.iloc[0] / n), 4),
        "modal_day_interval": modal_gap,
        "modal_interval_share": round(float(modal_gap_share), 4),
    }


def _run_permutation_test(
    wait_df: pd.DataFrame,
    obs_pair_counts: Dict[Tuple[int, int], int],
    obs_slot_counts: Dict[Tuple[int, int, int], int],
    n_shuffles: int,
    seed: int = SEED,
) -> Tuple[Dict[Tuple[int, int], Tuple[float, float, float]], Dict[Tuple[int, int, int], Tuple[float, float, float]]]:
    """Shuffle waiting taxi IDs within each (zone, hour_of_day) group n_shuffles times.

    Returns dicts mapping key -> (expected_mean, std, empirical_p_value).
    """
    rng = np.random.default_rng(seed)

    # Pre-group by (zone, hour) storing compact integer arrays
    groups = []
    for (zone_idx, hour), g in wait_df.groupby(["_zone_idx", "_hour"], sort=False):
        t_codes = g["_ts_code"].to_numpy(dtype=np.int32)
        u_ts, ts_inv = np.unique(t_codes, return_inverse=True)
        # Only groups with at least 2 timestamps & >= 2 rows can change on permutation
        if len(u_ts) < 1 or len(g) < 2:
            continue
        # Count slot occupancy per timestamp index
        counts_per_ts = np.bincount(ts_inv)
        if counts_per_ts.max() < 2:
            continue
        taxi_arr = g["_taxi_idx"].to_numpy(dtype=np.int32)
        # Store order of ts_inv sorted so slicing by timestamp is contiguous
        order = np.argsort(ts_inv, kind="mergesort")
        ts_sorted = ts_inv[order]
        boundaries = np.flatnonzero(np.diff(ts_sorted)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(ts_sorted)]))
        # Keep only slices with length >= 2 (smaller slices produce 0 pairs)
        multi_slices = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 2]
        slot_id = int(zone_idx) * 24 + int(hour)
        groups.append((slot_id, taxi_arr.copy(), order, multi_slices))

    pair_sum: Dict[Tuple[int, int], float] = defaultdict(float)
    pair_sumsq: Dict[Tuple[int, int], float] = defaultdict(float)
    pair_ge: Dict[Tuple[int, int], int] = defaultdict(int)

    slot_sum: Dict[Tuple[int, int, int], float] = defaultdict(float)
    slot_sumsq: Dict[Tuple[int, int, int], float] = defaultdict(float)
    slot_ge: Dict[Tuple[int, int, int], int] = defaultdict(int)

    tracked_pairs = set(obs_pair_counts.keys())
    tracked_slots = set(obs_slot_counts.keys())

    for _ in range(n_shuffles):
        sim_pair: Dict[Tuple[int, int], int] = defaultdict(int)
        sim_slot: Dict[Tuple[int, int, int], int] = defaultdict(int)

        for slot_id, taxi_arr, _, multi_slices in groups:
            perm = rng.permutation(taxi_arr)
            for s, e in multi_slices:
                chunk = perm[s:e]
                # Deduplicate within same timestamp in case shuffle lands same taxi twice
                if len(chunk) == 2:
                    a, b = int(chunk[0]), int(chunk[1])
                    if a == b:
                        continue
                    if a > b:
                        a, b = b, a
                    pk = (a, b)
                    if pk in tracked_pairs:
                        sim_pair[pk] += 1
                    sk = (a, b, slot_id)
                    if sk in tracked_slots:
                        sim_slot[sk] += 1
                else:
                    uniq = sorted(set(int(x) for x in chunk))
                    for a, b in combinations(uniq, 2):
                        pk = (a, b)
                        if pk in tracked_pairs:
                            sim_pair[pk] += 1
                        sk = (a, b, slot_id)
                        if sk in tracked_slots:
                            sim_slot[sk] += 1

        for pk, c in sim_pair.items():
            pair_sum[pk] += c
            pair_sumsq[pk] += c * c
            if c >= obs_pair_counts[pk]:
                pair_ge[pk] += 1

        for sk, c in sim_slot.items():
            slot_sum[sk] += c
            slot_sumsq[sk] += c * c
            if c >= obs_slot_counts[sk]:
                slot_ge[sk] += 1

    def finalize(obs_dict, s_dict, sq_dict, ge_dict):
        res = {}
        for k, obs in obs_dict.items():
            mean = s_dict[k] / n_shuffles
            var = max(0.0, sq_dict[k] / n_shuffles - mean * mean)
            std = float(np.sqrt(var))
            p_val = (ge_dict[k] + 1) / (n_shuffles + 1)
            res[k] = (float(mean), std, float(p_val))
        return res

    return (
        finalize(obs_pair_counts, pair_sum, pair_sumsq, pair_ge),
        finalize(obs_slot_counts, slot_sum, slot_sumsq, slot_ge),
    )


def _check_nonstop_cooccurrence(train: pd.DataFrame, pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], int]:
    """Count how often each pair is in the same (timestamp, zone) when NOT stopped (< 10 min)."""
    if not {"taxi_id", "timestamp", "zone", "longest_stop_min"}.issubset(train.columns):
        return {p: 0 for p in pairs}
    moving = train.loc[train["longest_stop_min"] < MEETING_STOP_MIN, ["timestamp", "zone", "taxi_id"]].dropna()
    moving = moving.drop_duplicates()
    # Filter to taxis appearing in target pairs for speed
    taxis_needed = {t for p in pairs for t in p}
    moving = moving[moving["taxi_id"].isin(taxis_needed)]
    if moving.empty:
        return {p: 0 for p in pairs}
    m = moving.merge(moving, on=["timestamp", "zone"], suffixes=("_a", "_b"))
    m = m[m["taxi_id_a"] < m["taxi_id_b"]]
    vc = m.groupby(["taxi_id_a", "taxi_id_b"]).size()
    return {p: int(vc.get(p, 0)) for p in pairs}


def _check_id_handoffs(
    train: pd.DataFrame,
    meetings: pd.DataFrame,
    primary_pair: Tuple[str, str],
    slot_candidates: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Detect whether another taxi ID takes over a suspect's slot/partner after it stops appearing."""
    if meetings.empty or not primary_pair:
        return []

    handoffs: List[Dict[str, Any]] = []
    taxi_ranges = train.groupby("taxi_id")["timestamp"].agg(["min", "max", "count"])
    primary_zone = meetings[(meetings["taxi_a"] == primary_pair[0]) & (meetings["taxi_b"] == primary_pair[1])]["zone"].mode()
    primary_hour = meetings[(meetings["taxi_a"] == primary_pair[0]) & (meetings["taxi_b"] == primary_pair[1])]["hour"].mode()
    if primary_zone.empty or primary_hour.empty:
        return []
    pz, ph = str(primary_zone.iloc[0]), int(primary_hour.iloc[0])

    # Search for any other taxi meeting either primary member at the same (zone, hour)
    for member in primary_pair:
        other = primary_pair[1] if member == primary_pair[0] else primary_pair[0]
        partner_rows = meetings[
            (meetings["zone"] == pz)
            & (meetings["hour"] == ph)
            & ((meetings["taxi_a"] == other) | (meetings["taxi_b"] == other))
        ].copy()
        if partner_rows.empty:
            continue
        partner_rows["partner"] = np.where(partner_rows["taxi_a"] == other, partner_rows["taxi_b"], partner_rows["taxi_a"])
        other_partners = partner_rows[partner_rows["partner"] != member]
        if other_partners.empty:
            continue
        for cand, grp in other_partners.groupby("partner"):
            if len(grp) < 2:
                continue
            m_last = taxi_ranges.loc[member, "max"] if member in taxi_ranges.index else None
            c_first = taxi_ranges.loc[cand, "min"] if cand in taxi_ranges.index else None
            m_meet_last = meetings[
                (meetings["zone"] == pz)
                & (meetings["hour"] == ph)
                & ((meetings["taxi_a"] == member) | (meetings["taxi_b"] == member))
                & ((meetings["taxi_a"] == other) | (meetings["taxi_b"] == other))
            ]["timestamp"].max()
            c_meet_first = grp["timestamp"].min()
            is_sequential = bool(pd.notna(m_meet_last) and c_meet_first > m_meet_last)
            if is_sequential or len(grp) >= 3:
                handoffs.append({
                    "anchor_taxi": str(other),
                    "original_taxi": str(member),
                    "candidate_replacement": str(cand),
                    "zone": pz,
                    "hour": ph,
                    "meetings_with_anchor": int(len(grp)),
                    "original_last_meeting": str(pd.Timestamp(m_meet_last).date()) if pd.notna(m_meet_last) else None,
                    "candidate_first_meeting": str(pd.Timestamp(c_meet_first).date()),
                    "sequential_handoff": is_sequential,
                })
    return handoffs


def _plot_timeline(meetings: pd.DataFrame, network_ids: List[str], plots_dir: Path) -> None:
    """Timeline plot of every training meeting involving the network (date x hour, coloured by zone)."""
    net_set = set(network_ids)
    sub = meetings[meetings["taxi_a"].isin(net_set) & meetings["taxi_b"].isin(net_set)].copy()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not sub.empty:
        zones = sorted(sub["zone"].unique())
        cmap = plt.get_cmap("tab10")
        for i, z in enumerate(zones):
            sz = sub[sub["zone"] == z]
            ax.scatter(
                sz["date"], sz["hour"],
                s=95, color=cmap(i % 10), edgecolor="black", linewidth=0.7,
                alpha=0.9, label=f"{z} (n={len(sz)})", zorder=3,
            )
        ax.set_yticks(range(0, 24, 2))
        ax.set_ylim(-0.8, 23.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(title="Zone", loc="best", fontsize=8)
        id_str = ", ".join(network_ids)
        ax.set_title(f"Plot 8 — Network Training Meetings Timeline ({id_str})", fontweight="bold")
        fig.text(
            0.5, 0.01,
            f"Takeaway: {len(sub)} training meetings detected for network IDs ({id_str}) across {sub['date'].nunique()} distinct days.",
            ha="center", fontsize=9, style="italic",
        )
    else:
        ax.text(0.5, 0.5, "No qualifying network meetings found.", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Plot 8 — Network Training Meetings Timeline", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Hour of day (Paris local time)")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(plots_dir / "08_network_timeline.png")
    plt.close(fig)


def run_network_detection(
    train: pd.DataFrame,
    output_dir: Path,
    raw_train: Optional[pd.DataFrame] = None,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Discover the Ghost & Contact taxi IDs purely from train data and audit look-alikes."""
    n_shuffles = max(1000, int(n_shuffles))
    plots_dir = output_dir / "plots"
    ensure_dirs(output_dir, plots_dir)

    tr = train.copy()
    tr["timestamp"] = pd.to_datetime(tr["timestamp"])

    meetings = _build_meeting_events(tr, MEETING_STOP_MIN)
    if meetings.empty:
        empty_res = {"network_ids": [], "pairs": [], "slot_signals": [], "handoffs": [], "lookalikes": []}
        (output_dir / "network_summary.json").write_text(json.dumps(empty_res, indent=2), encoding="utf-8")
        print("[network] No meeting events found in train.")
        return empty_res

    # Build compact integer indices for fast permutation test
    wait = tr.loc[tr["longest_stop_min"] >= MEETING_STOP_MIN, ["timestamp", "zone", "taxi_id"]].dropna()
    wait = wait.drop_duplicates(subset=["timestamp", "zone", "taxi_id"]).copy()
    wait["_hour"] = pd.to_datetime(wait["timestamp"]).dt.hour.astype(np.int32)
    wait["_zone_idx"], zone_uniques = pd.factorize(wait["zone"])
    wait["_taxi_idx"], taxi_uniques = pd.factorize(wait["taxi_id"])
    wait["_ts_code"], _ = pd.factorize(wait["timestamp"])

    taxi_to_idx = {t: int(i) for i, t in enumerate(taxi_uniques)}
    idx_to_taxi = {int(i): str(t) for i, t in enumerate(taxi_uniques)}
    zone_to_idx = {z: int(i) for i, z in enumerate(zone_uniques)}
    idx_to_zone = {int(i): str(z) for i, z in enumerate(zone_uniques)}

    # Observed counts (ordered by integer index to match permutation keys)
    obs_pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    obs_slot_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
    for r in meetings.itertuples(index=False):
        a, b = taxi_to_idx[r.taxi_a], taxi_to_idx[r.taxi_b]
        if a > b:
            a, b = b, a
        obs_pair_counts[(a, b)] += 1
        sid = zone_to_idx[r.zone] * 24 + int(r.hour)
        obs_slot_counts[(a, b, sid)] += 1

    print(f"[network] Running {n_shuffles:,} Monte Carlo shuffles across {len(wait):,} waiting events...")
    pair_null, slot_null = _run_permutation_test(wait, obs_pair_counts, obs_slot_counts, n_shuffles=n_shuffles, seed=seed)

    # Assemble pair-level table
    pair_rows = []
    for (a, b), obs in obs_pair_counts.items():
        exp, std, pval = pair_null[(a, b)]
        ta, tb = sorted((idx_to_taxi[a], idx_to_taxi[b]))
        sub = meetings[(meetings["taxi_a"] == ta) & (meetings["taxi_b"] == tb)]
        z = (obs - exp) / max(std, 1e-6)
        reg = _compute_regularity(sub)
        pair_rows.append({
            "taxi_a": ta,
            "taxi_b": tb,
            "obs": int(obs),
            "expected": round(exp, 3),
            "std": round(std, 3),
            "ratio_obs_exp": round(obs / max(exp, 0.05), 2),
            "z_score": round(float(z), 2),
            "p_value": round(float(pval), 5),
            **reg,
        })
    pair_df = pd.DataFrame(pair_rows).sort_values(["z_score", "obs", "distinct_days"], ascending=[False, False, False]).reset_index(drop=True)

    # Assemble (pair, zone, hour)-level table
    slot_rows = []
    for (a, b, sid), obs in obs_slot_counts.items():
        if obs < 2:
            continue
        exp, std, pval = slot_null[(a, b, sid)]
        ta, tb = sorted((idx_to_taxi[a], idx_to_taxi[b]))
        z_idx, hour = divmod(sid, 24)
        z_name = idx_to_zone[z_idx]
        sub = meetings[(meetings["taxi_a"] == ta) & (meetings["taxi_b"] == tb) & (meetings["zone"] == z_name) & (meetings["hour"] == hour)]
        z_sc = (obs - exp) / max(std, 1e-6)
        reg = _compute_regularity(sub)
        slot_rows.append({
            "taxi_a": ta,
            "taxi_b": tb,
            "zone": z_name,
            "hour": int(hour),
            "obs": int(obs),
            "expected": round(exp, 3),
            "std": round(std, 3),
            "ratio_obs_exp": round(obs / max(exp, 0.05), 2),
            "z_score": round(float(z_sc), 2),
            "p_value": round(float(pval), 5),
            **reg,
        })
    slot_df = pd.DataFrame(slot_rows)
    if not slot_df.empty:
        slot_df = slot_df.sort_values(["z_score", "obs", "distinct_days"], ascending=[False, False, False]).reset_index(drop=True)

    # Choose primary network pair: combine strong (pair, zone, hour) signal with pair-level evidence
    if not slot_df.empty and (
        slot_df.iloc[0]["z_score"] > pair_df.iloc[0]["z_score"] + 0.5
        or (slot_df.iloc[0]["p_value"] < 0.01 and slot_df.iloc[0]["obs"] >= 3)
    ):
        top_src = slot_df.iloc[0]
        selection_basis = "(pair, zone, hour) regularity + permutation z-score"
    else:
        top_src = pair_df.iloc[0]
        selection_basis = "pair-level permutation z-score"

    primary_pair = (str(top_src["taxi_a"]), str(top_src["taxi_b"]))
    network_ids = sorted(set(primary_pair))

    # Check for ID handoffs / takeover (more than two IDs!)
    handoffs = _check_id_handoffs(tr, meetings, primary_pair, slot_df)
    for h in handoffs:
        if h["sequential_handoff"] or h["meetings_with_anchor"] >= 3:
            if h["candidate_replacement"] not in network_ids:
                network_ids.append(h["candidate_replacement"])
    network_ids = sorted(set(network_ids))

    # Build look-alike ruling-out table for primary pair + top 5 other candidate pairs
    candidate_pairs: List[Tuple[str, str]] = [primary_pair]
    # Add top pairs from both pair_df and slot_df
    for df_src in (slot_df, pair_df):
        if df_src.empty:
            continue
        for r in df_src.head(10).itertuples(index=False):
            p = (str(r.taxi_a), str(r.taxi_b))
            if p not in candidate_pairs:
                candidate_pairs.append(p)
            if len(candidate_pairs) >= TOP_LOOKALIKES + 1:
                break
        if len(candidate_pairs) >= TOP_LOOKALIKES + 1:
            break

    # Precompute taxi partner diversity & waiting counts
    partner_sets: Dict[str, Counter] = defaultdict(Counter)
    for r in meetings.itertuples(index=False):
        partner_sets[r.taxi_a][r.taxi_b] += 1
        partner_sets[r.taxi_b][r.taxi_a] += 1

    # Check moving (non-stopped) co-occurrence
    nonstop_co = _check_nonstop_cooccurrence(tr, candidate_pairs)

    # Check raw (pre-clean) meeting counts if available
    raw_pair_counts: Dict[Tuple[str, str], int] = {}
    if raw_train is not None and not raw_train.empty:
        raw_m = _build_meeting_events(raw_train, MEETING_STOP_MIN)
        if not raw_m.empty:
            vc = raw_m.groupby(["taxi_a", "taxi_b"]).size()
            raw_pair_counts = {(a, b): int(c) for (a, b), c in vc.items()}

    # Build pair lookup from pair_df
    pair_lookup = {(r["taxi_a"], r["taxi_b"]): r for r in pair_df.to_dict("records")}
    slot_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not slot_df.empty:
        for r in slot_df.to_dict("records"):
            k = (r["taxi_a"], r["taxi_b"])
            if k not in slot_lookup:
                slot_lookup[k] = r

    # Solo waiting counts in top (zone, hour) for lunch-break test
    wait_slot_days = wait.copy()
    wait_slot_days["date"] = pd.to_datetime(wait_slot_days["timestamp"]).dt.normalize()
    taxi_zh_days = wait_slot_days.groupby(["taxi_id", "zone", "hour" if "hour" in wait_slot_days else "_hour"])["date"].nunique()

    lookalikes = []
    for p in candidate_pairs:
        ta, tb = p
        pr = pair_lookup.get(p, {})
        sr = slot_lookup.get(p, {})
        obs_pair = int(pr.get("obs", 0))
        tot_a = sum(partner_sets[ta].values())
        tot_b = sum(partner_sets[tb].values())
        share_a = obs_pair / max(tot_a, 1)
        share_b = obs_pair / max(tot_b, 1)
        top_z = sr.get("zone", pr.get("top_zone"))
        top_h = sr.get("hour", pr.get("top_hour"))
        days_a_slot = int(taxi_zh_days.get((ta, top_z, top_h), 0))
        days_b_slot = int(taxi_zh_days.get((tb, top_z, top_h), 0))
        lookalikes.append({
            "pair": f"{ta} & {tb}",
            "role": "NETWORK" if p == primary_pair else "look-alike",
            "obs_total": obs_pair,
            "exp_total": pr.get("expected", 0.0),
            "z_pair": pr.get("z_score", 0.0),
            "p_pair": pr.get("p_value", 1.0),
            "top_slot": f"{top_z} @ {int(top_h):02d}:00" if top_h is not None else "n/a",
            "obs_slot": int(sr.get("obs", 0)),
            "exp_slot": sr.get("expected", 0.0),
            "z_slot": sr.get("z_score", 0.0),
            "distinct_days": int(pr.get("distinct_days", 0)),
            "top_zone_share": pr.get("top_zone_share", 0.0),
            "top_hour_share": pr.get("top_hour_share", 0.0),
            "modal_day_interval": pr.get("modal_day_interval"),
            "modal_interval_share": pr.get("modal_interval_share", 0.0),
            "partners_a": len(partner_sets[ta]),
            "partners_b": len(partner_sets[tb]),
            "pair_share_of_a": round(share_a, 3),
            "pair_share_of_b": round(share_b, 3),
            "slot_days_a": days_a_slot,
            "slot_days_b": days_b_slot,
            "nonstop_cooccur": nonstop_co.get(p, 0),
            "raw_obs_pre_clean": raw_pair_counts.get(p, obs_pair),
        })

    # Extract canonical training meeting pattern for the network
    net_set = set(network_ids)
    net_meetings = meetings[meetings["taxi_a"].isin(net_set) & meetings["taxi_b"].isin(net_set)].copy()
    pattern: Dict[str, Any] = {}
    if not net_meetings.empty:
        slot_counts = net_meetings.groupby(["zone", "hour"]).size().sort_values(ascending=False)
        best_z, best_h = slot_counts.index[0]
        pat_sub = net_meetings[(net_meetings["zone"] == best_z) & (net_meetings["hour"] == best_h)]
        reg = _compute_regularity(pat_sub)
        # Compute driving stats during meeting hours vs non-meeting hours for network taxis
        meet_keys = set(zip(net_meetings["timestamp"], net_meetings["zone"]))
        net_rows = tr[tr["taxi_id"].isin(net_set)].copy()
        net_rows["is_meeting"] = [
            (ts, z) in meet_keys and ls >= MEETING_STOP_MIN
            for ts, z, ls in zip(net_rows["timestamp"], net_rows["zone"], net_rows["longest_stop_min"])
        ]
        m_km = net_rows.loc[net_rows["is_meeting"], "km_driven"]
        nm_km = net_rows.loc[~net_rows["is_meeting"], "km_driven"]

        pattern = {
            "primary_zone": str(best_z),
            "primary_hour": int(best_h),
            "n_meetings_primary_slot": int(len(pat_sub)),
            "n_meetings_total": int(len(net_meetings)),
            "all_slots": [
                {"zone": str(z), "hour": int(h), "count": int(c)}
                for (z, h), c in slot_counts.head(5).items()
            ],
            "meeting_dates": [str(pd.Timestamp(d).date()) for d in sorted(pat_sub["date"].unique())],
            "meeting_km_mean": round(float(m_km.mean()), 2) if len(m_km) else None,
            "meeting_km_median": round(float(m_km.median()), 2) if len(m_km) else None,
            "non_meeting_km_mean": round(float(nm_km.mean()), 2) if len(nm_km) else None,
            "non_meeting_km_median": round(float(nm_km.median()), 2) if len(nm_km) else None,
            **reg,
        }

    # Plot timeline
    _plot_timeline(meetings, network_ids, plots_dir)

    result = {
        "n_shuffles": n_shuffles,
        "selection_basis": selection_basis,
        "network_ids": network_ids,
        "primary_pair": list(primary_pair),
        "pattern": pattern,
        "handoffs": handoffs,
        "lookalikes": lookalikes,
        "top_pairs": pair_df.head(15).to_dict("records"),
        "top_slot_signals": slot_df.head(15).to_dict("records") if not slot_df.empty else [],
    }
    (output_dir / "network_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Write markdown report
    md = [
        "# Mission 3 — Network Detection Summary",
        "",
        f"- **Detected network taxi IDs (computed by code):** `{', '.join(network_ids)}`",
        f"- **Selection basis:** {selection_basis}",
        f"- **Monte Carlo shuffles:** {n_shuffles:,} within each `(zone, hour_of_day)` group",
        "",
    ]
    if pattern:
        md.extend([
            "## Meeting Pattern (Train Only)",
            f"- **Primary zone:** `{pattern['primary_zone']}`",
            f"- **Primary hour:** `{pattern['primary_hour']:02d}:00` (Paris local time)",
            f"- **Meetings in primary slot:** {pattern['n_meetings_primary_slot']} (total across all slots: {pattern['n_meetings_total']})",
            f"- **Distinct days:** {pattern.get('distinct_days', 0)} ({pattern.get('first_meeting')} → {pattern.get('last_meeting')})",
            f"- **Modal day interval:** every {pattern.get('modal_day_interval')} day(s) (share: {pattern.get('modal_interval_share', 0)*100:.1f}%)",
            f"- **Top weekday:** {pattern.get('top_weekday')} (share: {pattern.get('top_weekday_share', 0)*100:.1f}%)",
            f"- **Network `km_driven` during meeting hours:** median `{pattern.get('meeting_km_median')}` km (mean `{pattern.get('meeting_km_mean')}` km) vs non-meeting median `{pattern.get('non_meeting_km_median')}` km",
            "",
        ])

    md.extend([
        "## Look-Alike Audit (Network vs Top Candidates)",
        "",
        "| pair | role | obs | exp | z (pair) | top slot | slot obs/exp | z (slot) | partners (A/B) | non-stop co-occur | raw obs |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|",
    ])
    for r in lookalikes:
        md.append(
            f"| {r['pair']} | {r['role']} | {r['obs_total']} | {r['exp_total']:.2f} | {r['z_pair']:.2f} | "
            f"{r['top_slot']} | {r['obs_slot']}/{r['exp_slot']:.2f} | {r['z_slot']:.2f} | "
            f"{r['partners_a']}/{r['partners_b']} | {r['nonstop_cooccur']} | {r['raw_obs_pre_clean']} |"
        )

    md.extend(["", "## ID Handoff / Takeover Check"])
    if handoffs:
        for h in handoffs:
            md.append(
                f"- Anchor `{h['anchor_taxi']}`: `{h['original_taxi']}` (last `{h['original_last_meeting']}`) "
                f"-> `{h['candidate_replacement']}` (first `{h['candidate_first_meeting']}`, "
                f"{h['meetings_with_anchor']} meetings, sequential={h['sequential_handoff']})"
            )
    else:
        md.append("- No clear replacement/handoff ID detected in the primary `(zone, hour)` meeting slot.")

    (output_dir / "network_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[network] Detected network IDs: {network_ids}")
    if pattern:
        print(
            f"[network] Pattern: zone={pattern['primary_zone']}, hour={pattern['primary_hour']:02d}:00, "
            f"n={pattern['n_meetings_primary_slot']}, interval={pattern.get('modal_day_interval')}d"
        )
    return result
