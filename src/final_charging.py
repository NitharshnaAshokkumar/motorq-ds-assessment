import pandas as pd

MIN_RISE_OFF = 3.0       # % jump when ignition OFF
MIN_RISE_ON = 7.0        # % jump when ignition ON
MIN_DURATION_MIN = 10    # debounce noise
MAX_GAP_MIN = 360        # merge sessions within 6 hrs


def build_charging_events_from_battery(
    battery: pd.DataFrame,
    ignition_events: pd.DataFrame
) -> pd.DataFrame:

    events = []

    for vehicle_id, df in battery.groupby("vehicle_id"):
        df = df.sort_values("ts").reset_index(drop=True)

        # Time gap
        df["dt_min"] = df["ts"].diff().dt.total_seconds() / 60

        # Break large gaps
        df["block"] = (df["dt_min"].isna() | (df["dt_min"] > MAX_GAP_MIN)).cumsum()

        for _, block in df.groupby("block"):
            block = block.reset_index(drop=True)
            block["delta"] = block["battery_pct"].diff()

            inc = block["delta"] > 0
            if inc.sum() == 0:
                continue

            block["run"] = (inc != inc.shift()).cumsum()

            for _, seg in block[inc].groupby("run"):
                start_idx = seg.index.min() - 1
                if start_idx < 0:
                    continue

                start = block.iloc[start_idx]
                end = block.iloc[seg.index.max()]

                duration = (end["ts"] - start["ts"]).total_seconds() / 60
                rise = end["battery_pct"] - start["battery_pct"]

                if duration < MIN_DURATION_MIN:
                    continue  # debounce noise

                # Ignition state during charge
                ign = ignition_events[
                    (ignition_events["vehicle_id"] == vehicle_id) &
                    (ignition_events["event_ts"].between(start["ts"], end["ts"])) &
                    (ignition_events["event"] == "ignitionOn")
                ]

                ignition_state = "ON" if not ign.empty else "OFF"

                # %-jump qualification
                min_rise = MIN_RISE_ON if ignition_state == "ON" else MIN_RISE_OFF
                if rise < min_rise:
                    continue

                events.append({
                    "vehicle_id": vehicle_id,
                    "start_ts": start["ts"],
                    "end_ts": end["ts"],
                    "delta_battery_pct": round(rise, 2),
                    "duration_min": round(duration, 1),
                    "ignition_state": ignition_state,
                    "real_charge": True
                })

    return pd.DataFrame(events)
