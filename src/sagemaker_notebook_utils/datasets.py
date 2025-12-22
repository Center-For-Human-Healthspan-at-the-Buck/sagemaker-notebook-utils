# src/sagemaker_notebook_utils/datasets.py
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
    domain_col: str = "domain"

    # Optional: hardcode a default release per source (fast and deterministic)
    # NOTE: with the "one table per source" model, this is usually not enough
    # because releases differ by domain; keep it empty unless you really mean it.
    default_release_by_source: Dict[str, str] = field(default_factory=dict)

    # If no default release is configured, auto-pick latest release_id (per domain) via Athena.
    infer_latest_release_if_missing: bool = True


def table_name(source: str, domain: str) -> str:
    """
    Canonical mapping from (source, domain) -> Glue table name.

    Your current Glue layout is:
      - ONE table per source (e.g., scientific_wellness)
      - partitions: release_id, domain
      - Location: s3://.../bronze/source=scientific_wellness/
    So the table name is just the source.
    """
    return source


def get_latest_release_id(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str,
    release_col: str = "release_id",
    domain_col: str = "domain",
    ctas_approach: Optional[bool] = None,
) -> str:
    """
    Returns the latest release_id for a given (source table, domain partition).
    Works best if release_id is a sortable string like YYYY_MM_DD_HHMM.
    """
    tbl = table_name(source, domain)
    db = client._db_for_tier(tier)

    df = client.query(
        sql=(
            f"SELECT max({release_col}) AS release_id "
            f"FROM {db}.{tbl} "
            f"WHERE {domain_col} = '{domain}'"
        ),
        database=db,
        ctas_approach=ctas_approach,
    )

    rid = df.iloc[0]["release_id"]
    if rid is None or (isinstance(rid, float) and pd.isna(rid)):
        raise ValueError(
            f"No {release_col} values found for domain='{domain}' in {tier}.{tbl}"
        )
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
    limit: Optional[int] = None,  # default: load all
    defaults: Optional[DatasetDefaults] = None,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Convenience wrapper:
      load(client, source="scientific_wellness", domain="clients", tier="bronze")

    With your current model:
      - table = source
      - partitions include: release_id, domain
    """
    defaults = defaults or DatasetDefaults()
    tbl = table_name(source, domain)

    if release_id is None:
        if source in defaults.default_release_by_source:
            # NOTE: applies to all domains (only use if that's truly intended)
            release_id = defaults.default_release_by_source[source]
        elif defaults.infer_latest_release_if_missing:
            release_id = get_latest_release_id(
                client,
                source=source,
                domain=domain,
                tier=tier,
                release_col=defaults.release_col,
                domain_col=defaults.domain_col,
                ctas_approach=ctas_approach,
            )

    # IMPORTANT: your AthenaClient.load must accept domain=... and filter by it
    return client.load(
        table=tbl,
        tier=tier,
        domain=domain,
        release_id=release_id,
        where=where,
        columns=columns,
        limit=limit,
        release_col=defaults.release_col,
        domain_col=defaults.domain_col,
        ctas_approach=ctas_approach,
    )


def list_releases(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str = "bronze",
    release_col: str = "release_id",
    domain_col: str = "domain",
    limit: int = 50,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    List available releases for a given (source, domain).
    """
    tbl = table_name(source, domain)
    db = client._db_for_tier(tier)

    sql = f"""
    SELECT {release_col} AS release_id, COUNT(*) AS n
    FROM {db}.{tbl}
    WHERE {domain_col} = '{domain}'
    GROUP BY {release_col}
    ORDER BY {release_col} DESC
    LIMIT {int(limit)}
    """
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)