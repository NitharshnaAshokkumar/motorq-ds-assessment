import pandas as pd
import numpy as np

def find_column(df, candidates):
    """
    Find first matching column (case-insensitive)
    """
    col_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in col_map:
            return col_map[c.lower()]
    return None

def parse_timestamp(series: pd.Series) -> pd.Series:
    """
    Convert string / epoch timestamps to UTC datetime
    """
    if pd.api.types.is_numeric_dtype(series):
        median = np.nanmedian(series)
        unit = "ms" if median > 1e12 else "s"
        return pd.to_datetime(series, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")

def standardize_binary(series: pd.Series) -> pd.Series:
    """
    Convert ignition-like signals to 0/1
    """
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0) > 0).astype("Int64")

    s = series.astype(str).str.lower().str.strip()
    mapping = {
        "on": 1, "off": 0,
        "true": 1, "false": 0,
        "1": 1, "0": 0,
        "yes": 1, "no": 0
    }
    return s.map(mapping).astype("Int64")
