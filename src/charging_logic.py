import pandas as pd

MAX_GAP_MIN = 360        # 6 hours
MIN_RISE_PCT = 5
MIN_DURATION_MIN = 10

def detect_charging_events(battery_df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect charging sessions as sustained battery percentage increases.
    Safe against non-contiguous indices.
    """

    events = []

    for vehicle_id, df in battery_df.groupby("vehicle_id"):
        df = df.sort_values("ts").reset_index(drop=True)

        # Time gap between consecutive points (minutes)
        df["dt_min"] = df["ts"].diff().dt.total_seconds() / 60

        # Break into blocks if gap too large
        df["block_id"] = (df["dt_min"].isna() | (df["dt_min"] > MAX_GAP_MIN)).cumsum()

        for _, block in df.groupby("block_id"):
            block = block.reset_index(drop=True)

            # Battery change
            block["delta"] = block["battery_pct"].diff()

            # Increasing points
            inc = block["delta"] > 0
            if inc.sum() == 0:
                continue

            # Runs of increasing battery
            block["run_id"] = (inc != inc.shift()).cumsum()

            for run_id, seg in block[inc].groupby("run_id"):
                start_pos = seg.index.min() - 1

                # Guard: ensure start_pos is valid
                if start_pos < 0:
                    continue

                start = block.iloc[start_pos]
                end = block.iloc[seg.index.max()]

                rise = end["battery_pct"] - start["battery_pct"]
                duration = (end["ts"] - start["ts"]).total_seconds() / 60

                if rise >= MIN_RISE_PCT and duration >= MIN_DURATION_MIN:
                    events.append({
                        "vehicle_id": vehicle_id,
                        "start_ts": start["ts"],
                        "end_ts": end["ts"],
                        "start_battery_pct": start["battery_pct"],
                        "end_battery_pct": end["battery_pct"],
                        "rise_pct": rise,
                        "duration_min": duration
                    })

    return pd.DataFrame(events)
