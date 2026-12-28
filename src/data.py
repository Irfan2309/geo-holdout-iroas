import numpy as np
import pandas as pd

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = json.loads((ROOT / "source.json").read_text())


def acquire(folder=ROOT / "data" / "raw"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "example.csv"
    cached = path.exists()
    try:
        if cached:
            content = path.read_bytes()
        else:
            with urlopen(SOURCE["source_url"], timeout=60) as response:
                content = response.read()
    except OSError as exc:
        raise RuntimeError(f"Cannot retrieve experiment data: {exc}") from exc
    if (
        len(content) != SOURCE["size_bytes"]
        or hashlib.sha256(content).hexdigest() != SOURCE["sha256"]
    ):
        raise ValueError(
            "Dataset checksum or size mismatch. Inspect the source or cached file."
        )
    if not cached:
        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            temp.write(content)
        Path(temp.name).replace(path)
    return path


START, END, COOL = map(pd.Timestamp, ("2020-11-04", "2020-12-01", "2020-12-16"))
COLUMNS = ["date", "geo", "pair", "assignment", "response", "cost"]


def validate(raw, expected_pairs=57):
    absent = set(COLUMNS) - set(raw)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")
    df = raw[COLUMNS].copy()
    missing = df.isna().sum()
    if missing.any() or df.empty:
        raise ValueError(f"Empty or missing data: {missing.to_dict()}")
    df["date"] = pd.to_datetime(df.date, format="ISO8601", errors="raise")
    if not df.date.eq(df.date.dt.normalize()).all():
        raise ValueError("Expected daily observations at midnight")
    for name in COLUMNS[1:]:
        v = pd.to_numeric(df[name], errors="raise")
        if not np.isfinite(v).all():
            raise ValueError(f"Non-finite {name}")
        if name in ["geo", "pair", "assignment"]:
            if not (v % 1 == 0).all() or (v < 0).any():
                raise ValueError(f"Invalid integer identifier: {name}")
            v = v.astype("int64")
        df[name] = v
    if not df.assignment.isin([1, 2]).all():
        raise ValueError("Unknown assignment")
    if df.duplicated(["date", "geo"]).any():
        raise ValueError("Duplicate market/date")
    markets = df[["geo", "pair", "assignment"]].drop_duplicates()
    if markets.geo.duplicated().any():
        raise ValueError("Inconsistent pair or assignment for market")
    if (
        len(markets) != 2 * expected_pairs
        or markets.pair.nunique() != expected_pairs
        or markets.duplicated(["pair", "assignment"]).any()
    ):
        raise ValueError("Expected complete pairs with one market in each arm")
    first, last = df.date.min(), df.date.max()
    if (
        first >= START
        or last < COOL
        or len(df) != ((last - first).days + 1) * len(markets)
    ):
        raise ValueError("Incomplete daily market coverage or experiment windows")
    df["period"] = np.select(
        [df.date < START, df.date <= END, df.date <= COOL],
        ["pre", "experiment", "cooldown"],
        default="after",
    )
    return df
