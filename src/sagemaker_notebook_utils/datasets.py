from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Dict

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetDefaults:
    """
    Defaults to make load(source=..., domain=...) feel 'just works'.
    """
    release_col: str = "release_id"
    # Optional: hardcode a default release per source (fast and deterministic)
    default_release_by_source: Dict[str, str] = field(default_factory=dict)
    # If no default release is configured, we can auto-pick latest release_id via Athena.
    infer_latest_release_if_missing: bool = True


def table_name(source: str, domain: str) -> str:
    """
    Canonical mapping from (source, domain) -> Glue table name.
    """
    return f"{source}_{domain}"


def get_latest_release_id(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str,
    release_col: str = "release_id",
    ctas_approach: Optional[bool] = None,
) -> str:
    """
    Returns the latest release_id seen for a given dataset table.
    Works best if release_id is a partition or a sortable string like YYYY_MM_DD_HHMM.
    """
    tbl = table_name(source, domain)

    # Use MAX() which works well for sortable release_id strings.
    df = client.query(
        sql=f"SELECT max({release_col}) AS release_id FROM {client._db_for_tier(tier)}.{tbl}",
        database=client._db_for_tier(tier),
        ctas_approach=ctas_approach,
    )

    rid = df.iloc[0]["release_id"]
    if rid is None or (isinstance(rid, float) and pd.isna(rid)):
        raise ValueError(f"No {release_col} values found in {tier}.{tbl}")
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
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Convenience wrapper:
      load(client, source="scientific_wellness", domain="clients", tier="bronze")

    - Maps (source, domain) -> glue table name
    - Optionally filters by release_id
    - If release_id is missing, can pick default or infer latest
    """
    defaults = defaults or DatasetDefaults()
    tbl = table_name(source, domain)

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
                ctas_approach=ctas_approach,
            )

    return client.load(
        table=tbl,
        tier=tier,
        release_id=release_id,
        where=where,
        columns=columns,
        limit=limit,
        release_col=defaults.release_col,
        ctas_approach=ctas_approach,
    )


def list_releases(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str = "bronze",
    release_col: str = "release_id",
    limit: int = 50,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    List available releases for a dataset.
    """
    tbl = table_name(source, domain)
    return client.list_versions(
        table=tbl,
        tier=tier,
        version_col=release_col,
        limit=limit,
        ctas_approach=ctas_approach,
    )