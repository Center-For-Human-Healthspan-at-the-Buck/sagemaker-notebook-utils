"""
TEST VERSION of datasets.py for experimenting with unified table.

This allows you to test the unified table architecture without affecting
other users who are still using the 76 separate tables.

Usage in SageMaker notebook:
    # Install this package locally in your notebook
    !pip install -e ~/sagemaker-notebook-utils
    
    # Use the test version
    from sagemaker_notebook_utils import datasets_test as datasets
    
    # Everything else works the same
    sources = datasets.list_sources(client, tier="bronze")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetSchema:
    """
    TEST: Unified table with automatic schema discovery.
    
    Uses scientific_wellness_unified_test table for safe experimentation.
    
    Assumes a single table per source, partitioned by:
      - release_id (string) - FIRST partition key
      - domain (string) - SECOND partition key

    Your Glue tables are named like:
      bronze db:  hh_dev_bronze
      table:      scientific_wellness_unified_test   (TEST table)
    
    Schema is discovered automatically per partition from TSV headers.
    Different domains can have different columns.
    
    Note: S3 structure is release_id/domain/ (not domain/release_id/)
    """
    release_col: str = "release_id"
    domain_col: str = "domain"


def table_name(source: str) -> str:
    # TEST: Use the test table name
    if source == "scientific_wellness":
        return "scientific_wellness_unified_test"
    return source


def _qident(name: str) -> str:
    return f'"{name}"'


def _require(value: Optional[str], name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} is required.")
    return str(value)


def _tables_to_df(tables_obj) -> pd.DataFrame:
    """
    awswrangler has changed return types across versions.
    Normalize anything into a DataFrame.
    """
    if tables_obj is None:
        return pd.DataFrame()

    if isinstance(tables_obj, pd.DataFrame):
        return tables_obj

    try:
        items = list(tables_obj)
    except TypeError:
        return pd.DataFrame()

    if not items:
        return pd.DataFrame()

    if isinstance(items[0], str):
        return pd.DataFrame({"Name": items})

    if isinstance(items[0], dict):
        return pd.DataFrame(items)

    return pd.DataFrame({"Name": [str(x) for x in items]})


def list_sources(
    client: AthenaClient,
    *,
    tier: str,
    source_prefix: Optional[str] = None,
    limit: int = 500,
) -> pd.DataFrame:
    """
    TEST: List available sources (filters to show test table only).
    
    Returns a DataFrame with a 'source' column.
    """
    tier = _require(tier, "tier")
    db = client._db_for_tier(tier)

    import awswrangler as wr

    tables_obj = wr.catalog.get_tables(database=db)
    tables = _tables_to_df(tables_obj)

    if tables.empty:
        return pd.DataFrame({"source": []})

    if "Table" in tables.columns:
        sources = tables["Table"].astype(str)
    elif "Name" in tables.columns:
        sources = tables["Name"].astype(str)
    elif "TableName" in tables.columns:
        sources = tables["TableName"].astype(str)
    else:
        sources = tables.iloc[:, 0].astype(str)

    # TEST: Filter to show only the test table
    sources = sources[sources == "scientific_wellness_unified_test"]
    
    # Map back to the logical source name
    out = pd.DataFrame({"source": ["scientific_wellness"] if len(sources) > 0 else []})
    return out


def list_releases(
    client: AthenaClient,
    *,
    tier: str,
    source: str,
    domain: Optional[str] = None,
    schema: Optional[DatasetSchema] = None,
    limit: int = 200,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    List release_ids available for a (tier, source), optionally restricted to one domain.
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")

    schema = schema or DatasetSchema()
    tbl = table_name(source)
    db = client._db_for_tier(tier)

    release_col = _qident(schema.release_col)
    domain_col = _qident(schema.domain_col)

    where = ""
    if domain is not None:
        where = f"WHERE {domain_col} = '{domain}'"

    sql = f"""
    SELECT {release_col} AS release_id, COUNT(*) AS n
    FROM {db}.{tbl}
    {where}
    GROUP BY {release_col}
    ORDER BY {release_col} DESC
    LIMIT {int(limit)}
    """
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)


def list_domains(
    client: AthenaClient,
    *,
    tier: str,
    source: str,
    release_id: Optional[str] = None,
    schema: Optional[DatasetSchema] = None,
    limit: int = 500,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    List domains available for a (tier, source), optionally restricted to one release_id.
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")

    schema = schema or DatasetSchema()
    tbl = table_name(source)
    db = client._db_for_tier(tier)

    release_col = _qident(schema.release_col)
    domain_col = _qident(schema.domain_col)

    where = ""
    if release_id is not None:
        where = f"WHERE {release_col} = '{release_id}'"

    sql = f"""
    SELECT {domain_col} AS domain, COUNT(*) AS n
    FROM {db}.{tbl}
    {where}
    GROUP BY {domain_col}
    ORDER BY {domain_col} ASC
    LIMIT {int(limit)}
    """
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)


def load(
    client: AthenaClient,
    *,
    tier: str,
    source: str,
    release_id: str,
    domain: str,
    where: Optional[str] = None,
    columns: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    schema: Optional[DatasetSchema] = None,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Load data for a specific (tier, source, release_id, domain).
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")
    release_id = _require(release_id, "release_id")
    domain = _require(domain, "domain")

    schema = schema or DatasetSchema()
    tbl = table_name(source)
    db = client._db_for_tier(tier)

    sel = ", ".join(columns) if columns else "*"

    domain_col = _qident(schema.domain_col)
    release_col = _qident(schema.release_col)

    filters = [
        f"{release_col} = '{release_id}'",
        f"{domain_col} = '{domain}'",
    ]
    if where:
        filters.append(f"({where})")

    where_sql = "WHERE " + " AND ".join(filters)
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

    sql = f"SELECT {sel} FROM {db}.{tbl} {where_sql} {limit_sql}"
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)

