# src/trg_events.py
from __future__ import annotations

import re
import pandas as pd
import numpy as np


def _normalize_str(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def _to_binary_from_val(val) -> float:
    """
    Convert TRG VAL for ignition-like signal into {0,1} if possible.
    Returns np.nan if unknown.
    """
    s = _normalize_str(val).lower()

    # common text forms
    if s in {"1", "on", "true", "yes", "start", "started"}:
        return 1.0
    if s in {"0", "off", "false", "no", "stop", "stopped"}:
        return 0.0

    # sometimes numeric strings like "2" etc -> treat >0 as ON
    try:
        f = float(s)
        if f == 0:
            return 0.0
        if f > 0:
            return 1.0
    except Exception:
        pass

    return np.nan


def extract_trg_ignition_events(trg: pd.DataFrame, mp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Extract IgnitionEvents from TRG.
    Expected TRG columns: CTS, PNID, NAME, VAL
    Expected mp_clean columns: vehicle_id, pnid  (pnid as string)
    Returns: vehicle_id | event | event_ts | source
    """
    required = {"CTS", "PNID", "NAME", "VAL"}
    missing = required - set(trg.columns)
    if missing:
        raise ValueError(f"TRG missing columns: {missing}")

    t = trg.copy()
    t["CTS"] = pd.to_datetime(t["CTS"], errors="coerce", utc=True)
    t["PNID"] = t["PNID"].astype(str)
    t["NAME"] = t["NAME"].astype(str)
    t["VAL"] = t["VAL"].astype(str)

    # Detect likely ignition signal names
    # (keep flexible: IGN_CYCL mentioned in brief; also 'ignition', 'ign', 'engine')
    ign_mask = t["NAME"].str.contains(r"(IGN_CYCL|IGNITION|ENGINE|IGN_)", case=False, regex=True)
    ign = t[ign_mask].copy()

    if ign.empty:
        # Return empty but correct schema
        return pd.DataFrame(columns=["vehicle_id", "event", "event_ts", "source"])

    ign["ignition_on"] = ign["VAL"].apply(_to_binary_from_val)
    ign = ign.dropna(subset=["CTS", "ignition_on"])

    # Map pnid -> vehicle_id
    mp2 = mp_clean.copy()
    if "pnid" not in mp2.columns or "vehicle_id" not in mp2.columns:
        raise ValueError("mp_clean must contain columns ['vehicle_id','pnid']")

    mp2["pnid"] = mp2["pnid"].astype(str)
    ign = ign.merge(mp2[["vehicle_id", "pnid"]], left_on="PNID", right_on="pnid", how="left")
    ign = ign.dropna(subset=["vehicle_id"])

    ign = ign.sort_values(["vehicle_id", "CTS"])
    ign["prev"] = ign.groupby("vehicle_id")["ignition_on"].shift(1)

    # keep only transitions (state changes)
    ign_evt = ign[(ign["prev"].notna()) & (ign["ignition_on"] != ign["prev"])].copy()

    ign_evt["event"] = np.where(ign_evt["ignition_on"] == 1, "ignitionOn", "ignitionOff")
    ign_evt = ign_evt.rename(columns={"CTS": "event_ts"})
    ign_evt["source"] = "TRG"

    return ign_evt[["vehicle_id", "event", "event_ts", "source"]]


def extract_trg_charging_status_events(trg: pd.DataFrame, mp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Produce ChargingStatusEvents from TRG:
    vehicle_id | event | event_ts
    event ∈ {Active, Abort, Completed}
    """
    required = {"CTS", "PNID", "NAME", "VAL"}
    missing = required - set(trg.columns)
    if missing:
        raise ValueError(f"TRG missing columns: {missing}")

    t = trg.copy()
    t["CTS"] = pd.to_datetime(t["CTS"], errors="coerce", utc=True)
    t["PNID"] = t["PNID"].astype(str)
    t["NAME"] = t["NAME"].astype(str)
    t["VAL"] = t["VAL"].astype(str)

    # Charging-related signal names (brief mentions CHARGE_STATE; keep flexible)
    chg_mask = t["NAME"].str.contains(r"(?:CHARGE|CHG|EVSE)", case=False, regex=True)
    chg = t[chg_mask].copy()
    if chg.empty:
        return pd.DataFrame(columns=["vehicle_id", "event", "event_ts", "source", "raw_name", "raw_val"])

    def map_charge_event(val: str) -> str | None:
        s = _normalize_str(val).lower()

        # Completed
        if re.search(r"(complete|completed|done|finish|finished)", s):
            return "Completed"

        # Abort / error
        if re.search(r"(abort|aborted|error|fail|failed|fault|cancel|cancelled|canceled)", s):
            return "Abort"

        # Active / charging
        if re.search(r"(active|charging|start|started|in_progress|progress|running)", s):
            return "Active"

        # numeric states sometimes used
        # Heuristic: 0=Abort/Idle, 1=Active, 2=Completed (common pattern)
        try:
            f = float(s)
            if f == 2:
                return "Completed"
            if f == 1:
                return "Active"
            if f == 0:
                return "Abort"
        except Exception:
            pass

        return None

    chg["event"] = chg["VAL"].apply(map_charge_event)
    chg = chg.dropna(subset=["CTS", "event"])

    mp2 = mp_clean.copy()
    mp2["pnid"] = mp2["pnid"].astype(str)
    chg = chg.merge(mp2[["vehicle_id", "pnid"]], left_on="PNID", right_on="pnid", how="left")
    chg = chg.dropna(subset=["vehicle_id"])

    chg = chg.rename(columns={"CTS": "event_ts"})
    chg["source"] = "TRG"
    chg["raw_name"] = chg["NAME"]
    chg["raw_val"] = chg["VAL"]

    return chg[["vehicle_id", "event", "event_ts", "source", "raw_name", "raw_val"]]
