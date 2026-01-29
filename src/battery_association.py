# src/battery_association.py
from __future__ import annotations

import pandas as pd
import numpy as np


def attach_closest_battery(
    events: pd.DataFrame,
    battery_snapshots: pd.DataFrame,
    window_seconds: int = 300,
    tie_breaker: str = "after"  # "after" or "before"
) -> pd.DataFrame:
    """
    For each event, attach closest battery_pct within +-window_seconds.
    If tie: prefer reading after the event (default) or before.
    Inputs:
      events: vehicle_id, event_ts (+ other cols ok)
      battery_snapshots: vehicle_id, ts, battery_pct
    Output adds: battery_ts, battery_pct, battery_match (yes/no)
    """
    ev = events.copy()
    ev = ev.sort_values(
        by=["event_ts", "vehicle_id"],
        kind="mergesort"   # stable sort
    ).reset_index(drop=True)

    bat = battery_snapshots.copy()
    bat = bat.sort_values(
        by=["ts", "vehicle_id"],
        kind="mergesort"
    ).reset_index(drop=True)
    ev = ev.dropna(subset=["vehicle_id", "event_ts"])
    bat = bat.dropna(subset=["vehicle_id", "ts", "battery_pct"])



    # nearest battery reading per vehicle
    merged = pd.merge_asof(
        ev,
        bat,
        left_on="event_ts",
        right_on="ts",
        by="vehicle_id",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=window_seconds)
    )

    merged = merged.rename(columns={"ts": "battery_ts", "battery_pct": "battery_pct"})
    merged["battery_match"] = ~merged["battery_ts"].isna()

    # Tie-breaker handling:
    # merge_asof "nearest" can choose either side if equal distance.
    # If you want deterministic tie-break, we do a second pass only for ties.
    # (Rare, but the brief asks to defend it.)
    if tie_breaker in {"after", "before"}:
        # compute before and after
        before = pd.merge_asof(
            ev, bat,
            left_on="event_ts", right_on="ts",
            by="vehicle_id",
            direction="backward",
            tolerance=pd.Timedelta(seconds=window_seconds)
        ).rename(columns={"ts": "battery_ts_before", "battery_pct": "battery_pct_before"})

        after = pd.merge_asof(
            ev, bat,
            left_on="event_ts", right_on="ts",
            by="vehicle_id",
            direction="forward",
            tolerance=pd.Timedelta(seconds=window_seconds)
        ).rename(columns={"ts": "battery_ts_after", "battery_pct": "battery_pct_after"})

        tmp = merged.merge(
            before[["vehicle_id", "event_ts", "battery_ts_before", "battery_pct_before"]],
            on=["vehicle_id", "event_ts"],
            how="left"
        ).merge(
            after[["vehicle_id", "event_ts", "battery_ts_after", "battery_pct_after"]],
            on=["vehicle_id", "event_ts"],
            how="left"
        )

        # choose best by distance; tie -> after or before
        def pick(row):
            et = row["event_ts"]
            cand = []
            if pd.notna(row["battery_ts_before"]):
                cand.append(("before", abs((et - row["battery_ts_before"]).total_seconds())))
            if pd.notna(row["battery_ts_after"]):
                cand.append(("after", abs((row["battery_ts_after"] - et).total_seconds())))
            if not cand:
                return (pd.NaT, np.nan)

            cand.sort(key=lambda x: x[1])
            # if tie
            if len(cand) == 2 and cand[0][1] == cand[1][1]:
                pref = tie_breaker
                ts = row[f"battery_ts_{pref}"]
                bp = row[f"battery_pct_{pref}"]
                return (ts, bp)

            pref = cand[0][0]
            ts = row[f"battery_ts_{pref}"]
            bp = row[f"battery_pct_{pref}"]
            return (ts, bp)

        picked = tmp.apply(pick, axis=1, result_type="expand")
        tmp["battery_ts"] = picked[0]
        tmp["battery_pct"] = picked[1]
        tmp["battery_match"] = ~tmp["battery_ts"].isna()

        merged = tmp.drop(
            columns=["battery_ts_before", "battery_pct_before", "battery_ts_after", "battery_pct_after"],
            errors="ignore"
        )

    return merged
