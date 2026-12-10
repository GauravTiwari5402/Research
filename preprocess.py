"""
Data Preprocessing & Feature Engineering Pipeline
Project: Machine Learning-Based Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring
Author: Gaurav Tiwari (M.Tech CSE, PSIT Kanpur)
"""

import argparse
import numpy as np
import pandas as pd


RENAME_MAP = {
    "field1": "temperature_c",
    "field2": "humidity_pct",
    "field3": "mq135_aqi_raw",
    "field4": "mq4_ch4_raw",
    "field5": "proximity_cm",
    "field6": "mq2_combustible_raw",
    "field7": "gps_latitude",
    "field8": "gps_longitude",
}


def assign_hazard_class(row: pd.Series) -> str:
    """Assign 4-level confined-space hazard class based on multi-sensor reference criteria."""
    mq2 = row["mq2_combustible_raw"]
    mq4 = row["mq4_ch4_raw"]
    mq135 = row["mq135_aqi_raw"]
    temp = row["temperature_c"]
    hum = row["humidity_pct"]

    if (mq2 >= 15) or (mq4 >= 10) or (mq135 >= 200) or (mq2 >= 10 and mq4 >= 6):
        return "Critical"
    elif (mq2 >= 6) or (mq4 >= 4) or (mq135 >= 115) or (temp >= 37 and mq135 >= 100):
        return "Hazardous"
    elif (mq2 >= 3) or (mq4 >= 3) or (mq135 >= 65) or (hum >= 88) or (temp >= 37):
        return "Warning"
    else:
        return "Safe"


def build_enhanced_dataset(input_csv: str, output_csv: str) -> pd.DataFrame:
    raw_df = pd.read_csv(input_csv)
    df = raw_df.drop(columns=["latitude", "longitude", "elevation", "status"], errors="ignore").copy()
    df = df.rename(columns=RENAME_MAP)

    # Timestamp parsing and session segmentation (>30 min gap = new session)
    df["timestamp"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    time_diff_min = df["timestamp"].diff().dt.total_seconds().div(60).fillna(0)
    df["session_id"] = (time_diff_min > 30).cumsum() + 1

    # Remove initial hardware boot/test records (entries 1-4)
    df = df[df["entry_id"] > 4].copy().reset_index(drop=True)

    # Sensor fault detection flags (Stage 2 Section 3.4.4)
    df["dht11_fault"] = (
        ((df["temperature_c"] == 0) & (df["humidity_pct"] == 0))
        | df["temperature_c"].isna()
        | df["humidity_pct"].isna()
    ).astype(int)

    df["gps_fix_valid"] = (
        (df["gps_latitude"] != 0)
        & (df["gps_longitude"] != 0)
        & df["gps_latitude"].notna()
        & df["gps_longitude"].notna()
    ).astype(int)

    # Session-scoped imputation for DHT11 dropouts while preserving fault flag
    df.loc[df["dht11_fault"] == 1, ["temperature_c", "humidity_pct"]] = np.nan
    df["temperature_c"] = df.groupby("session_id")["temperature_c"].transform(lambda s: s.ffill().bfill())
    df["humidity_pct"] = df.groupby("session_id")["humidity_pct"].transform(lambda s: s.ffill().bfill())
    df["temperature_c"] = df["temperature_c"].fillna(df["temperature_c"].median())
    df["humidity_pct"] = df["humidity_pct"].fillna(df["humidity_pct"].median())

    for col in ["mq135_aqi_raw", "mq4_ch4_raw", "proximity_cm", "mq2_combustible_raw"]:
        df[col] = df.groupby("session_id")[col].transform(lambda s: s.ffill().bfill()).fillna(df[col].median())

    df["gps_lat_last_known"] = df["gps_latitude"].replace(0.0, np.nan).ffill().fillna(0.0)
    df["gps_lon_last_known"] = df["gps_longitude"].replace(0.0, np.nan).ffill().fillna(0.0)

    # Multi-sensor temporal & fusion features
    for col in ["mq2_combustible_raw", "mq4_ch4_raw", "mq135_aqi_raw", "temperature_c", "humidity_pct"]:
        df[f"{col}_roll3"] = df.groupby("session_id")[col].transform(lambda s: s.rolling(3, min_periods=1).mean()).round(2)
        df[f"{col}_delta"] = df.groupby("session_id")[col].diff().fillna(0).round(2)

    df["total_gas_raw_sum"] = (df["mq2_combustible_raw"] + df["mq4_ch4_raw"] + df["mq135_aqi_raw"]).round(2)
    df["temp_humidity_ratio"] = (df["temperature_c"] / (df["humidity_pct"] + 1.0)).round(4)

    # Reference hazard labels
    df["hazard_class"] = df.apply(assign_hazard_class, axis=1)
    label_map = {"Safe": 0, "Warning": 1, "Hazardous": 2, "Critical": 3}
    df["hazard_label"] = df["hazard_class"].map(label_map)

    output_cols = [
        "entry_id", "created_at", "session_id",
        "mq2_combustible_raw", "mq4_ch4_raw", "mq135_aqi_raw",
        "temperature_c", "humidity_pct", "proximity_cm",
        "gps_latitude", "gps_longitude", "gps_lat_last_known", "gps_lon_last_known",
        "dht11_fault", "gps_fix_valid",
        "mq2_combustible_raw_roll3", "mq4_ch4_raw_roll3", "mq135_aqi_raw_roll3",
        "temperature_c_roll3", "humidity_pct_roll3",
        "mq2_combustible_raw_delta", "mq4_ch4_raw_delta", "mq135_aqi_raw_delta",
        "temperature_c_delta", "humidity_pct_delta",
        "total_gas_raw_sum", "temp_humidity_ratio",
        "hazard_class", "hazard_label",
    ]
    df_final = df[output_cols].copy()
    df_final.to_csv(output_csv, index=False)
    print(f"Saved enhanced dataset ({len(df_final)} rows, {len(df_final.columns)} cols) -> {output_csv}")
    return df_final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhance ThingSpeak confined-space sensor dataset.")
    parser.add_argument("--input", default="data/raw/feeds_raw.csv", help="Path to raw ThingSpeak CSV")
    parser.add_argument("--output", default="data/processed/confined_space_enhanced_dataset.csv", help="Output CSV path")
    args = parser.parse_args()
    build_enhanced_dataset(args.input, args.output)
