from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Dict

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetDefaults:
    """
    Defaults to make load(source=..., domain=...) feel 'just works'.
    Assumes a *single table per source* with partitions: release_id, domain.
    """
    release_col: str = "release_id"
    domain_col: str = "domain"

    # Optional: hardcode a default release per source (fast and deterministic)
    default_release_by_source: Dict[str, str] = field(default_factory=dict)

    # If no default release is configured, we can auto-pick latest release_id via Athena.
    infer_latest_release_if_missing: bool = True


def table_name(source: str) -> str:
    """
    Canonical mapping from source -> Glue table name.
    With your new schema, the table contains all domains and releases via partitions.
    """
    return source


def _quote_ident(name: str) -> str:
    # Athena is usually forgiving, but this helps if you ever use reserved-ish column names.
    return f'"{name}"'


def get_latest_release_id(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str,
    defaults: DatasetDefaults,
    ctas_approach: Optional[bool] = None,
) -> str:
    """
    Returns the latest release_id for a given source+domain.
    Uses MAX(release_id) assuming sortable strings like YYYY_MM_DD_HHMM.
    """
    tbl = table_name(source)
    db = client._db_for_tier(tier)

    release_col = _quote_ident(defaults.release_col)
    domain_col = _quote_ident(defaults.domain_col)

    sql = (
        f"SELECT max({release_col}) AS release_id "
        f"FROM {db}.{tbl} "
        f"WHERE {domain_col} = '{domain}'"
    )

    df = client.query(sql=sql, database=db, ctas_approach=ctas_approach)

    rid = df.iloc[0]["release_id"]
    if rid is None or (isinstance(rid, float) and pd.isna(rid)):
        raise ValueError(f"No {defaults.release_col} values found for domain='{domain}' in {tier}.{tbl}")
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
    limit: Optional[int] = None,   # default None = load all
    defaults: Optional[DatasetDefaults] = None,
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Load data from a partitioned (release_id, domain) table.

    Always filters by domain.
    Filters by release_id if provided; otherwise chooses a default or infers latest.

    Example:
        df = load(client, source="scientific_wellness", domain="clients", tier="bronze", limit=20)
    """
    defaults = defaults or DatasetDefaults()

    tbl = table_name(source)
    db = client._db_for_tier(tier)

    if release_id is None:
        if source in defaults.default_release_by_source:
            release_id = defaults.default_release_by_source[source]
        elif defaults.infer_latest_release_if_missing:
            release_id = get_latest_release_id(
                client,
                source=source,
                domain=domain,
                tier=tier,
                defaults=defaults,
                ctas_approach=ctas_approach,
            )

    sel = ", ".join(columns) if columns else "*"

    domain_col = _quote_ident(defaults.domain_col)
    release_col = _quote_ident(defaults.release_col)

    filters = [f"{domain_col} = '{domain}'"]
    if release_id is not None:
        filters.append(f"{release_col} = '{release_id}'")
    if where:
        filters.append(f"({where})")

    where_sql = "WHERE " + " AND ".join(filters)
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

    sql = f"SELECT {sel} FROM {db}.{tbl} {where_sql} {limit_sql}"
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)


def list_releases(
    client: AthenaClient,
    *,
    source: str,
    domain: str,
    tier: str = "bronze",
    defaults: Optional[DatasetDefaults] = None,
    limit: int = 50,from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import pandas as pd

from .athena import AthenaClient


@dataclass(frozen=True)
class DatasetSchema:
    """
    Assumes a single table per source, partitioned by:
      - release_id (string)
      - domain     (string)

    Your Glue tables are named like:
      bronze db:  hh_dev_bronze
      table:      scientific_wellness   (== source)
    """
    release_col: str = "release_id"
    domain_col: str = "domain"


def table_name(source: str) -> str:
    # With your convention, table == source
    return source


def _qident(name: str) -> str:
    # Quote identifiers (safe even if not needed)
    return f'"{name}"'


def _require(value: Optional[str], name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} is required.")
    return str(value)


def list_sources(
    client: AthenaClient,
    *,
    tier: str,
    source_prefix: Optional[str] = None,
    limit: int = 500,
) -> pd.DataFrame:
    """
    List available sources (i.e., table names) for a tier by querying Glue catalog.

    Returns a DataFrame with a 'source' column.
    """
    tier = _require(tier, "tier")
    db = client._db_for_tier(tier)

    # This uses awswrangler's Glue catalog listing.
    # It's the most reliable way to discover "sources" without you maintaining a registry.
    import awswrangler as wr  # local import to keep module light if unused

    tables = wr.catalog.get_tables(database=db)
    # `tables` is a DataFrame with a "Table" column in most wr versions; fall back if needed.
    if "Table" in tables.columns:
        sources = tables["Table"].astype(str)
    elif "Name" in tables.columns:
        sources = tables["Name"].astype(str)
    else:
        # Worst-case: just return whatever first column is
        sources = tables.iloc[:, 0].astype(str)

    if source_prefix:
        sources = sources[sources.str.startswith(source_prefix)]

    out = pd.DataFrame({"source": sources.sort_values().head(int(limit)).tolist()})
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
    Load data for a specific (tier, source, release_id, domain).

    With your design:
      - table == source
      - partitions include release_id and domain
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
    ctas_approach: Optional[bool] = None,
) -> pd.DataFrame:
    """
    List available release_ids for a given source+domain.
    """
    defaults = defaults or DatasetDefaults()

    tbl = table_name(source)
    db = client._db_for_tier(tier)

    domain_col = _quote_ident(defaults.domain_col)
    release_col = _quote_ident(defaults.release_col)

    sql = f"""
    SELECT {release_col} AS release_id, COUNT(*) AS n
    FROM {db}.{tbl}
    WHERE {domain_col} = '{domain}'
    GROUP BY {release_col}
    ORDER BY {release_col} DESC
    LIMIT {int(limit)}
    """
    return client.query(sql=sql, database=db, ctas_approach=ctas_approach)