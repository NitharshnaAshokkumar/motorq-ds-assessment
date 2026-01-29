import pandas as pd
import json

def load_csv(path: str) -> pd.DataFrame:
    """
    Load CSV and standardize column names
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def load_json(path: str):
    """
    Load JSON file
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
