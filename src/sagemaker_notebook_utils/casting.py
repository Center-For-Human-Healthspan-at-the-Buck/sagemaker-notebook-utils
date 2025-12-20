from __future__ import annotations

from typing import Iterable, Mapping, Optional

import pandas as pd


def autocast(
    df: pd.DataFrame,
    *,
    ints: Optional[Iterable[str]] = None,
    floats: Optional[Iterable[str]] = None,
    dates: Optional[Iterable[str]] = None,
    bools: Optional[Iterable[str]] = None,
    bool_map: Optional[Mapping[str, bool]] = None,
) -> pd.DataFrame:
    """
    Safe, notebook-friendly casting:
    - uses convert_dtypes for best-effort inference
    - coercion is non-throwing (bad values -> NA/NaN)
    """
    df = df.copy()
    df = df.convert_dtypes()

    ints = list(ints or [])
    floats = list(floats or [])
    dates = list(dates or [])
    bools = list(bools or [])

    for col in ints:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    for col in floats:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    default_bool_map = {
        "true": True, "false": False,
        "1": True, "0": False,
        "y": True, "n": False,
        "yes": True, "no": False,
        "t": True, "f": False,
    }
    bm = {**default_bool_map, **(bool_map or {})}

    for col in bools:
        if col in df.columns:
            s = df[col].astype("string").str.strip().str.lower()
            df[col] = s.map(bm).astype("boolean")

    return df