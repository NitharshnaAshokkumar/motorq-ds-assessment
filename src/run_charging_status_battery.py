# src/run_candidate_events_with_battery.py

import os
import pandas as pd
from src.battery_association import attach_closest_battery

def main():
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

    ignition_path = os.path.join(PROCESSED_DIR, "IgnitionEvents.csv")
    charging_path = os.path.join(PROCESSED_DIR, "ChargingStatusEvents.csv")
    battery_path = os.path.join(PROCESSED_DIR, "battery_snapshots.csv")
    output_path = os.path.join(PROCESSED_DIR, "CandidateEvents_withBattery.csv")

    # ---------- Load data ----------
    ignition = pd.read_csv(ignition_path)
    charging = pd.read_csv(charging_path)
    battery = pd.read_csv(battery_path)

    # ---------- Normalize datetime ----------
    ignition["event_ts"] = pd.to_datetime(ignition["event_ts"], errors="coerce", utc=True)
    charging["event_ts"] = pd.to_datetime(charging["event_ts"], errors="coerce", utc=True)
    battery["ts"] = pd.to_datetime(battery["ts"], errors="coerce", utc=True)

    # ---------- Normalize vehicle_id ----------
    ignition["vehicle_id"] = ignition["vehicle_id"].astype(str)
    charging["vehicle_id"] = charging["vehicle_id"].astype(str)
    battery["vehicle_id"] = battery["vehicle_id"].astype(str)

    # ---------- Tag event type ----------
    ignition["event_kind"] = "IgnitionEvent"
    charging["event_kind"] = "ChargingStatusEvent"

    # ---------- Combine candidate events ----------
    candidate_events = pd.concat(
        [
            ignition[["vehicle_id", "event", "event_ts", "source", "event_kind"]],
            charging[["vehicle_id", "event", "event_ts", "source", "event_kind"]]
        ],
        ignore_index=True
    )

    # ---------- Sort (CRITICAL for merge_asof) ----------
    candidate_events = candidate_events.sort_values(
        ["vehicle_id", "event_ts"]
    ).reset_index(drop=True)

    battery = battery.sort_values(
        ["vehicle_id", "ts"]
    ).reset_index(drop=True)

    # ---------- Attach closest battery (±300s) ----------
    candidate_with_battery = attach_closest_battery(
        events=candidate_events,
        battery_snapshots=battery,
        window_seconds=300,
        tie_breaker="before"
    )

    # ---------- Save output ----------
    candidate_with_battery.to_csv(output_path, index=False)

    print("✅ CandidateEvents_withBattery.csv created")
    print(f"📁 Location: {output_path}")

if __name__ == "__main__":
    main()
