# src/fuse_events.py
from __future__ import annotations

import pandas as pd
import numpy as np


def fuse_ignition_events(
    tlm_events: pd.DataFrame,
    trg_events: pd.DataFrame,
    syn_events: pd.DataFrame,
    dedupe_seconds: int = 5
) -> pd.DataFrame:
    """
    Combine ignition events from TLM/TRG/SYN into one IgnitionEvents output.
    Rules:
      - Prefer TLM over TRG over SYN when events overlap in time.
      - De-duplicate same vehicle+event within +-dedupe_seconds.
    """
    for df in (tlm_events, trg_events, syn_events):
        if df is None or df.empty:
            continue
        if "event_ts" not in df.columns:
            raise ValueError("All input ignition events must include 'event_ts'")

    all_df = pd.concat(
        [d for d in [tlm_events, trg_events, syn_events] if d is not None and not d.empty],
        ignore_index=True
    )
    if all_df.empty:
        return pd.DataFrame(columns=["vehicle_id", "event", "event_ts", "source"])

    all_df["event_ts"] = pd.to_datetime(all_df["event_ts"], errors="coerce", utc=True)
    all_df = all_df.dropna(subset=["vehicle_id", "event", "event_ts", "source"])

    # source priority
    prio = {"TLM": 0, "TRG": 1, "SYN": 2}
    all_df["prio"] = all_df["source"].map(prio).fillna(99).astype(int)

    all_df = all_df.sort_values(["vehicle_id", "event_ts", "prio"])

    # Deduplicate within window:
    # Keep earliest row; if within window, keep highest priority (lowest prio)
    keep_rows = []
    for (vid, ev), g in all_df.groupby(["vehicle_id", "event"], sort=False):
        g = g.sort_values(["event_ts", "prio"]).reset_index(drop=True)
        last_kept_ts = None
        last_kept_prio = None

        for i in range(len(g)):
            ts = g.loc[i, "event_ts"]
            p = g.loc[i, "prio"]

            if last_kept_ts is None:
                keep_rows.append(g.loc[i])
                last_kept_ts = ts
                last_kept_prio = p
                continue

            if abs((ts - last_kept_ts).total_seconds()) <= dedupe_seconds:
                # If current has better priority, replace last kept
                if p < last_kept_prio:
                    keep_rows[-1] = g.loc[i]
                    last_kept_ts = ts
                    last_kept_prio = p
                # else ignore current
            else:
                keep_rows.append(g.loc[i])
                last_kept_ts = ts
                last_kept_prio = p

    out = pd.DataFrame(keep_rows).drop(columns=["prio"], errors="ignore")
    out = out.sort_values(["vehicle_id", "event_ts"]).reset_index(drop=True)
    return out[["vehicle_id", "event", "event_ts", "source"]]
