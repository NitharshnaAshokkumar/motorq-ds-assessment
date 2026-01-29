# src/run_pipeline.py
from __future__ import annotations

import os
import ast
import pandas as pd

from src.data_loader import load_csv
from src.preprocessing import parse_timestamp, standardize_binary
from src.ignition_logic import detect_ignition_events
from src.trg_events import extract_trg_ignition_events, extract_trg_charging_status_events
from src.syn_events import load_syn_ignition_events
from src.fuse_events import fuse_ignition_events
from src.battery_association import attach_closest_battery
from src.final_charging import build_charging_events_from_battery


def build_mp_clean(map_path: str) -> pd.DataFrame:
    mp = load_csv(map_path)
    # MAP columns in your file: ID, IDS
    if "ID" not in mp.columns or "IDS" not in mp.columns:
        raise ValueError("MAP.csv must contain columns ['ID','IDS']")

    mp2 = mp.copy()
    mp2["IDS"] = mp2["IDS"].dropna().apply(ast.literal_eval)
    mp2 = mp2.explode("IDS").rename(columns={"ID": "vehicle_id", "IDS": "pnid"})
    mp2["vehicle_id"] = mp2["vehicle_id"].astype(str)
    mp2["pnid"] = mp2["pnid"].astype(str)
    return mp2


def main():
    RAW_DIR = os.path.join("data", "raw")
    OUT_DIR = os.path.join("data", "processed")
    os.makedirs(OUT_DIR, exist_ok=True)

    # -------- Load raw --------
    tlm = load_csv(os.path.join(RAW_DIR, "TLM.csv"))
    trg = load_csv(os.path.join(RAW_DIR, "TRG.csv"))
    mp_clean = build_mp_clean(os.path.join(RAW_DIR, "MAP.csv"))

    # -------- TLM normalize --------
    TLM_VEH = "VEHICLE_ID"
    TLM_TS = "TIMESTAMP"
    TLM_IGN = "IGNITION_STATUS"
    TLM_BATT = "EV_BATTERY_LEVEL"

    tlm[TLM_TS] = parse_timestamp(tlm[TLM_TS])
    tlm["ignition_on"] = standardize_binary(tlm[TLM_IGN])

    # battery snapshots
    battery = tlm[[TLM_VEH, TLM_TS, TLM_BATT]].copy()
    battery.columns = ["vehicle_id", "ts", "battery_pct"]
    battery = battery.dropna()
    battery = battery[(battery["battery_pct"] >= 0) & (battery["battery_pct"] <= 100)]

    battery_path = os.path.join(OUT_DIR, "battery_snapshots.csv")

    if os.path.exists(battery_path):
        os.remove(battery_path)

    battery.to_csv(battery_path, index=False)
    # -------- Ignition events from TLM --------
    tlm_events = detect_ignition_events(
        tlm=tlm,
        trg=None,
        vehicle_col=TLM_VEH,
        tlm_ts=TLM_TS,
        trg_ts=None
    ).rename(columns={"ts": "event_ts"})
    tlm_events["event"] = tlm_events["event_type"].replace({"IGNITION_ON": "ignitionOn", "IGNITION_OFF": "ignitionOff"})
    tlm_events = tlm_events[["vehicle_id", "event", "event_ts", "source"]].copy()
    tlm_events["source"] = "TLM"

    # -------- Ignition events from TRG --------
    trg_ign_events = extract_trg_ignition_events(trg, mp_clean)

    # -------- Ignition events from SYN --------
    syn_path = os.path.join(RAW_DIR, "SYN.json")
    if os.path.exists(syn_path):
        syn_events = load_syn_ignition_events(syn_path)
    else:
        syn_events = pd.DataFrame(columns=["vehicle_id", "event", "event_ts", "source"])

    # -------- Fuse ignition events --------
    ignition_events = fuse_ignition_events(tlm_events, trg_ign_events, syn_events, dedupe_seconds=5)
    ignition_events.to_csv(os.path.join(OUT_DIR, "IgnitionEvents.csv"), index=False)

    # -------- ChargingStatusEvents from TRG --------
    charging_status = extract_trg_charging_status_events(trg, mp_clean)
    charging_status.to_csv(os.path.join(OUT_DIR, "ChargingStatusEvents.csv"), index=False)

    # -------- Battery association (±300s) --------
    # Candidate events: ignition + charging status
    cand = pd.concat(
        [
            ignition_events.assign(event_kind="IgnitionEvent"),
            charging_status[["vehicle_id", "event", "event_ts", "source"]].assign(event_kind="ChargingStatusEvent")
        ],
        ignore_index=True
    )
    cand_with_batt = attach_closest_battery(
        cand,
        battery_snapshots=battery,
        window_seconds=300,
        tie_breaker="after"
    )
    cand_with_batt.to_csv(os.path.join(OUT_DIR, "CandidateEvents_withBattery.csv"), index=False)

    # -------- Final ChargingEvents (battery-based + ignition state) --------
    charging_events = build_charging_events_from_battery(
        battery=battery,
        ignition_events=ignition_events,
        min_rise_off=3.0,
        min_rise_on=7.0,
        min_duration_min=10.0,
        max_gap_min=360.0
    )
    charging_events.to_csv(os.path.join(OUT_DIR, "ChargingEvents.csv"), index=False)

    print("✅ Pipeline complete.")
    print(f"Outputs in: {OUT_DIR}")
    print("- IgnitionEvents.csv")
    print("- ChargingStatusEvents.csv")
    print("- CandidateEvents_withBattery.csv")
    print("- ChargingEvents.csv")
    print("- battery_snapshots.csv")


if __name__ == "__main__":
    main()
