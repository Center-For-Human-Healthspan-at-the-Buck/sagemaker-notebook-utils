from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetSchema:
    """
    Data lake structure with logical sources that map to multiple physical tables.
    
    Physical tables are named: {source}_{domain}
    Example: scientific_wellness_adverse_events, scientific_wellness_assessments, etc.
    
    Each table is partitioned by:
      - release_id (string)
      - domain     (string)
    
    The API presents a unified interface where users interact with logical sources
    (e.g., "scientific_wellness") rather than individual table names.
    """
    release_col: str = "release_id"
    domain_col: str = "domain"


def table_name(source: str, domain: str) -> str:
    """
    Construct physical table name from source and domain.
    
    Example: table_name("scientific_wellness", "adverse_events")
             -> "scientific_wellness_adverse_events"
    """
    return f"{source}_{domain}"


def _qident(name: str) -> str:
    # Quote identifiers (safe even if not needed)
    return f'"{name}"'


def _require(value: Optional[str], name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} is required.")
    return str(value)


def _tables_to_df(tables_obj) -> pd.DataFrame:
    """
    awswrangler has changed return types across versions.
    Normalize anything into a DataFrame.

    Handles:
      - pandas.DataFrame
      - generator/iterator/list of strings
      - generator/iterator/list of dicts
      - other iterables (best-effort string coercion)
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
    List available logical sources (high-level groupings) for a tier.
    
    Aggregates physical tables into logical sources by extracting prefixes.
    
    Example:
        Physical tables:
          - scientific_wellness_adverse_events
          - scientific_wellness_assessments
          - scientific_wellness_metabolomics_corrected
          (76 total)
        
        Returns:
          - scientific_wellness (1 logical source)
    
    Returns a DataFrame with a 'source' column.
    """
    tier = _require(tier, "tier")
    db = client._db_for_tier(tier)

    import awswrangler as wr

    tables_obj = wr.catalog.get_tables(database=db)
    tables = _tables_to_df(tables_obj)

    if tables.empty:
        return pd.DataFrame({"source": []})

    # Extract table names
    if "Table" in tables.columns:
        table_names = tables["Table"].astype(str)
    elif "Name" in tables.columns:
        table_names = tables["Name"].astype(str)
    elif "TableName" in tables.columns:
        table_names = tables["TableName"].astype(str)
    else:
        table_names = tables.iloc[:, 0].astype(str)

    # Extract unique source prefixes
    # Pattern: "source_domain" -> extract "source"
    sources = set()
    for table in table_names:
        if "_" in table:
            # Split on first underscore to get source prefix
            # "scientific_wellness_adverse_events" -> "scientific_wellness"
            parts = table.split("_", 1)
            source = parts[0]
            # Check if this looks like a source_domain pattern
            # (heuristic: if there's more after the first underscore, it's likely a domain)
            if len(parts) > 1:
                sources.add(source)
            else:
                sources.add(table)
        else:
            # No underscore, treat as standalone source
            sources.add(table)

    # Apply optional prefix filter
    if source_prefix:
        sources = {s for s in sources if s.startswith(source_prefix)}

    # Sort and limit
    sources_list = sorted(sources)[:int(limit)]
    
    return pd.DataFrame({"source": sources_list})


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
    
    If domain is not provided, queries all domains for the source and aggregates releases.
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")

    schema = schema or DatasetSchema()
    db = client._db_for_tier(tier)

    release_col = _qident(schema.release_col)
    domain_col = _qident(schema.domain_col)

    if domain is not None:
        # Query specific domain's table
        tbl = table_name(source, domain)
        sql = f"""
        SELECT {release_col} AS release_id, COUNT(*) AS n
        FROM {db}.{tbl}
        GROUP BY {release_col}
        ORDER BY {release_col} DESC
        LIMIT {int(limit)}
        """
    else:
        # Query all domain tables and aggregate
        # First, get all domains for this source
        domains_df = list_domains(client, tier=tier, source=source, limit=1000, ctas_approach=ctas_approach)
        
        if domains_df.empty:
            return pd.DataFrame({"release_id": [], "n": []})
        
        # Query first domain table to get releases (they should be consistent across domains)
        first_domain = domains_df.iloc[0]["domain"]
        tbl = table_name(source, first_domain)
        sql = f"""
        SELECT {release_col} AS release_id, COUNT(*) AS n
        FROM {db}.{tbl}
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
    List domains available for a (tier, source).
    
    Extracts domains from physical table names.
    
    Example:
        Physical tables:
          - scientific_wellness_adverse_events
          - scientific_wellness_assessments
          - scientific_wellness_metabolomics_corrected
        
        Returns: ['adverse_events', 'assessments', 'metabolomics_corrected']
    
    If release_id is provided, only returns domains that have data for that release.
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")

    db = client._db_for_tier(tier)
    
    import awswrangler as wr

    # Get all tables for this database
    tables_obj = wr.catalog.get_tables(database=db)
    tables = _tables_to_df(tables_obj)

    if tables.empty:
        return pd.DataFrame({"domain": []})

    # Extract table names
    if "Table" in tables.columns:
        table_names = tables["Table"].astype(str)
    elif "Name" in tables.columns:
        table_names = tables["Name"].astype(str)
    elif "TableName" in tables.columns:
        table_names = tables["TableName"].astype(str)
    else:
        table_names = tables.iloc[:, 0].astype(str)

    # Extract domains for this source
    # Pattern: "{source}_{domain}" -> extract domain
    domains = []
    prefix = f"{source}_"
    for table in table_names:
        if table.startswith(prefix):
            domain = table[len(prefix):]
            domains.append(domain)
    
    if not domains:
        return pd.DataFrame({"domain": []})
    
    # If release_id is provided, filter to domains that have that release
    if release_id is not None:
        schema = schema or DatasetSchema()
        release_col = _qident(schema.release_col)
        
        # Check each domain to see if it has this release
        valid_domains = []
        for domain in domains:
            tbl = table_name(source, domain)
            try:
                sql = f"""
                SELECT COUNT(*) as count
                FROM {db}.{tbl}
                WHERE {release_col} = '{release_id}'
                LIMIT 1
                """
                result = client.query(sql=sql, database=db, ctas_approach=ctas_approach)
                if not result.empty and result.iloc[0]['count'] > 0:
                    valid_domains.append(domain)
            except:
                # Table might not exist or query failed, skip
                continue
        domains = valid_domains
    
    # Sort and limit
    domains_sorted = sorted(domains)[:int(limit)]
    
    return pd.DataFrame({"domain": domains_sorted})


def load(
    client: AthenaClient,
    *,
    tier: str,            # REQUIRED (no default)
    source: str,          # REQUIRED
    release_id: str,      # REQUIRED
    domain: str,          # REQUIRED
    where: Optional[str] = None,
    columns: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,   # None = load all
    schema: Optional[DatasetSchema] = None,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Load data for a specific (tier, source, domain, release_id).

    Constructs the physical table name from source and domain.
    
    Example:
        load(client, tier="bronze", source="scientific_wellness", 
             domain="adverse_events", release_id="2019_05_31_2326")
        
        -> Queries table: scientific_wellness_adverse_events
        -> Filters: WHERE release_id = '2019_05_31_2326' AND domain = 'adverse_events'
    """
    tier = _require(tier, "tier")
    source = _require(source, "source")
    release_id = _require(release_id, "release_id")
    domain = _require(domain, "domain")

    schema = schema or DatasetSchema()
    tbl = table_name(source, domain)  # Construct physical table name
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