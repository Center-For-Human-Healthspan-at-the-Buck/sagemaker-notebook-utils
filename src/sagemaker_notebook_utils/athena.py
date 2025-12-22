from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd
import awswrangler as wr

from .config import AthenaConfig


@dataclass
class AthenaClient:
    """
    Thin convenience wrapper around awswrangler Athena queries.

    This class should stay "dumb":
    - It runs SQL against a tier database
    - It does NOT know about (source, domain, release_id) semantics
    """
    config: AthenaConfig

    def _db_for_tier(self, tier: str) -> str:
        if tier not in self.config.databases:
            raise ValueError(f"Unknown tier '{tier}'. Expected one of: {list(self.config.databases)}")
        return self.config.databases[tier]

    def query(
        self,
        *,
        sql: str,
        database: str,
        ctas_approach: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Run Athena SQL and return a DataFrame.
        """
        if ctas_approach is None:
            ctas_approach = self.config.ctas_approach_default

        return wr.athena.read_sql_query(
            sql=sql,
            database=database,
            workgroup=self.config.workgroup,
            ctas_approach=ctas_approach,
        )

    def load(
        self,
        *,
        table: str,
        tier: str = "bronze",
        where: Optional[str] = None,
        columns: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
        ctas_approach: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Load rows from an Athena/Glue table.

        - `table` is the Glue table name (e.g., "scientific_wellness")
        - `where` is a SQL predicate WITHOUT the 'WHERE' keyword
        """
        db = self._db_for_tier(tier)
        sel = ", ".join(columns) if columns else "*"

        where_sql = f"WHERE {where}" if where else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

        sql = f"SELECT {sel} FROM {db}.{table} {where_sql} {limit_sql}"
        return self.query(sql=sql, database=db, ctas_approach=ctas_approach)

    def list_versions(
        self,
        *,
        table: str,
        tier: str,
        version_col: str = "release_id",
        where: Optional[str] = None,
        limit: int = 50,
        ctas_approach: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        List distinct versions (e.g., release_id) optionally filtered by `where`.
        """
        db = self._db_for_tier(tier)
        where_sql = f"WHERE {where}" if where else ""

        sql = f"""
        SELECT {version_col} AS version, COUNT(*) AS n
        FROM {db}.{table}
        {where_sql}
        GROUP BY {version_col}
        ORDER BY {version_col} DESC
        LIMIT {int(limit)}
        """
        return self.query(sql=sql, database=db, ctas_approach=ctas_approach)