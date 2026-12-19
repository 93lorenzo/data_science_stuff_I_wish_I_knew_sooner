from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd

NYC_TAXI_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"


def download_trip_data(url: str = NYC_TAXI_URL) -> pd.DataFrame:
    """Download one month of NYC yellow-taxi trip records."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw_bytes = response.read()
    return pd.read_parquet(io.BytesIO(raw_bytes))


def prepare_trip_data(
    raw_df: pd.DataFrame,
    sample_size: int = 150_000,
    seed: int = 7,
) -> pd.DataFrame:
    """Clean, label, and sample taxi trips for the encoding examples.

    Credit-card trips are used because tip amounts are recorded for those payments.
    """
    df = raw_df[
        (raw_df["fare_amount"] > 0)
        & (raw_df["trip_distance"] > 0)
        & (raw_df["trip_distance"] < 100)
        & (raw_df["passenger_count"].between(1, 6))
        & (raw_df["payment_type"] == 1)
    ].copy()

    df["tip_pct"] = df["tip_amount"] / df["fare_amount"]
    df["well_tipped"] = (df["tip_pct"] >= 0.20).astype(int)
    df["PULocationID"] = df["PULocationID"].astype(str)

    columns = ["PULocationID", "well_tipped"]
    return df[columns].sample(n=sample_size, random_state=seed).reset_index(drop=True)


def add_random_id_column(
    df: pd.DataFrame, n_categories: int = 30_000, seed: int = 42, col_name: str = "random_id"
) -> pd.DataFrame:
    """Attach a purely random high-cardinality category, unrelated to any label.

    Used as a controlled negative control: any "signal" an encoder finds in
    this column is definitionally a leak, since the column is pure noise by
    construction.
    """
    rng = np.random.default_rng(seed)
    return df.assign(**{col_name: rng.integers(0, n_categories, size=len(df)).astype(str)})
