# src/syn_events.py
from __future__ import annotations

import json
import pandas as pd


def load_syn_ignition_events(path: str) -> pd.DataFrame:
    """
    SYN.json contains curated ignition-off moments.
    Schema can vary, so we parse defensively.

    Returns: vehicle_id | event | event_ts | source
    event is usually ignitionOff; if SYN includes explicit type, we respect it.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    rows = []

    def add_row(vehicle_id, ts, event="ignitionOff"):
        rows.append({"vehicle_id": str(vehicle_id), "event": event, "event_ts": ts, "source": "SYN"})

    # Case A: list of records
    if isinstance(obj, list):
        for r in obj:
            if not isinstance(r, dict):
                continue
            vid = r.get("vehicle_id") or r.get("VEHICLE_ID") or r.get("id") or r.get("ID")
            ts = r.get("ts") or r.get("timestamp") or r.get("event_ts") or r.get("TIMESTAMP")
            ev = r.get("event") or r.get("type") or "ignitionOff"
            if vid is not None and ts is not None:
                add_row(vid, ts, ev)

    # Case B: dict keyed by vehicle_id -> list of timestamps
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # v can be list of timestamps or list of dicts
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        ts = item.get("ts") or item.get("timestamp") or item.get("event_ts")
                        ev = item.get("event") or item.get("type") or "ignitionOff"
                        if ts is not None:
                            add_row(k, ts, ev)
                    else:
                        add_row(k, item, "ignitionOff")

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["vehicle_id", "event", "event_ts", "source"])

    df["event_ts"] = pd.to_datetime(df["event_ts"], errors="coerce", utc=True)
    df = df.dropna(subset=["vehicle_id", "event_ts"])
    df["event"] = df["event"].astype(str)
    return df[["vehicle_id", "event", "event_ts", "source"]]
