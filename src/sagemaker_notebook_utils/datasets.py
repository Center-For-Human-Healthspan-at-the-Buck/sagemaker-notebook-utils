from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Dict

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetDefaults:
    release_col: str = "release_id"
    domain_col: str = "domain"

    # Optional deterministic defaults
    default_release_by_source: Dict[str, str] = field(default_factory=dict)

    # Otherwise infer latest
    infer_latest_release_if_missing: bool = True


def get_latest_release_id(
    client: AthenaClient,
    *,
    source: str,
    tier: str,
    release_col: str = "release_id",
    domain_col: str = "domain",
    domain: Optional[str] = None,
) -> str:
    """
    Returns latest release_id for a source (optionally scoped to a domain).
    """
    db = client._db_for_tier(tier)

    where = f"WHERE {domain_col} = '{domain}'" if domain else ""
    sql = f"""
        SELECT max({release_col}) AS release_id
        FROM {db}.{source}
        {where}
    """

    df = client.query(sql=sql, database=db)
    rid = df.iloc[0]["release_id"]

    if rid is None or pd.isna(rid):
        raise ValueError(f"No {release_col} found for {source}")

    return str(rid)


def load(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str = "bronze",
    release_id: Optional[str] = None,
    where: Optional[str] = None,
    columns: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    defaults: Optional[DatasetDefaults] = None,
) -> pd.DataFrame:
    """
    Canonical dataset loader.

    Example:
      load(client,
           source="scientific_wellness",
           domain="clients",
           tier="bronze")
    """
    defaults = defaults or DatasetDefaults()

    if release_id is None:
        if source in defaults.default_release_by_source:
            release_id = defaults.default_release_by_source[source]
        elif defaults.infer_latest_release_if_missing:
            release_id = get_latest_release_id(
                client,
                source=source,
                domain=domain,
                tier=tier,
                release_col=defaults.release_col,
                domain_col=defaults.domain_col,
            )

    filters = [
        f"{defaults.domain_col} = '{domain}'",
        f"{defaults.release_col} = '{release_id}'",
    ]
    if where:
        filters.append(f"({where})")

    where_sql = " AND ".join(filters)

    return client.load(
        table=source,
        tier=tier,
        where=where_sql,
        columns=columns,
        limit=limit,
    )