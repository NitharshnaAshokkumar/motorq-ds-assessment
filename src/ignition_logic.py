# src/ignition_logic.py
import pandas as pd


def detect_ignition_events(tlm, trg, vehicle_col, tlm_ts, trg_ts):
    """
    Detect ignition ON/OFF events from TLM (and optionally TRG).

    Returns:
      vehicle_id | ts | event_type | source
    """
    records = []

    # -------- From TLM --------
    if tlm is not None and "ignition_on" in tlm.columns:
        tmp = tlm[[vehicle_col, tlm_ts, "ignition_on"]].dropna().copy()
        tmp = tmp.sort_values([vehicle_col, tlm_ts])

        tmp["prev"] = tmp.groupby(vehicle_col)["ignition_on"].shift(1)
        tmp = tmp[(tmp["prev"].notna()) & (tmp["ignition_on"] != tmp["prev"])]

        tmp["event_type"] = tmp["ignition_on"].map({
            1: "IGNITION_ON",
            0: "IGNITION_OFF"
        })

        tmp = tmp.rename(columns={
            vehicle_col: "vehicle_id",
            tlm_ts: "ts"
        })

        tmp["source"] = "TLM"
        records.append(tmp[["vehicle_id", "ts", "event_type", "source"]])

    # -------- From TRG (OPTIONAL) --------
    if trg is not None and trg_ts is not None and "ignition_on" in trg.columns:
        tmp = trg[["vehicle_id", trg_ts, "ignition_on"]].dropna().copy()
        tmp = tmp.sort_values(["vehicle_id", trg_ts])

        tmp["prev"] = tmp.groupby("vehicle_id")["ignition_on"].shift(1)
        tmp = tmp[(tmp["prev"].notna()) & (tmp["ignition_on"] != tmp["prev"])]

        tmp["event_type"] = tmp["ignition_on"].map({
            1: "IGNITION_ON",
            0: "IGNITION_OFF"
        })

        tmp = tmp.rename(columns={trg_ts: "ts"})
        tmp["source"] = "TRG"
        records.append(tmp[["vehicle_id", "ts", "event_type", "source"]])

    # -------- Final concat --------
    if not records:
        return pd.DataFrame(columns=["vehicle_id", "ts", "event_type", "source"])

    return pd.concat(records, ignore_index=True)
