from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import pandas as pd
import awswrangler as wr

from .config import AthenaConfig, TableRegistry


@dataclass
class AthenaClient:
    """
    Thin convenience wrapper around awswrangler Athena queries.

    Goals:
    - Make notebook usage dead simple: load(table=..., where=..., release_id=...)
    - Keep it safe-by-default (LIMIT)
    - Avoid CTAS unless explicitly enabled (prevents Glue CreateTable permissions issues)
    """
    config: AthenaConfig
    registry: TableRegistry = field(default_factory=TableRegistry)

    def _db_for_tier(self, tier: str) -> str:
        if tier not in self.config.databases:
            raise ValueError(f"Unknown tier '{tier}'. Expected one of: {list(self.config.databases)}")
        return self.config.databases[tier]

    def query(
        self,
        sql: str,
        database: str,
        *,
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
        table: str,
        *,
        tier: Optional[str] = None,
        release_id: Optional[str] = None,
        where: Optional[str] = None,
        columns: Optional[Iterable[str]] = None,
        limit: Optional[int] = 1000,
        release_col: str = "release_id",
        ctas_approach: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Load data from a Glue/Athena table.

        Assumptions:
        - If you pass release_id, the table has a column/partition named release_id
          (configurable via release_col).
        """
        resolved_tier, glue_table = self.registry.resolve(table, tier=tier)
        db = self._db_for_tier(resolved_tier)

        sel = ", ".join(columns) if columns else "*"

        filters = []
        if release_id:
            filters.append(f"{release_col} = '{release_id}'")
        if where:
            filters.append(f"({where})")

        where_sql = f"WHERE {' AND '.join(filters)}" if filters else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

        sql = f"SELECT {sel} FROM {db}.{glue_table} {where_sql} {limit_sql}"
        return self.query(sql, database=db, ctas_approach=ctas_approach)

    def list_versions(
        self,
        table: str,
        *,
        tier: Optional[str] = None,
        version_col: str = "release_id",
        limit: int = 50,
        ctas_approach: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        List distinct snapshot/release versions for a table.
        """
        resolved_tier, glue_table = self.registry.resolve(table, tier=tier)
        db = self._db_for_tier(resolved_tier)

        sql = f"""
        SELECT {version_col} AS version, COUNT(*) AS n
        FROM {db}.{glue_table}
        GROUP BY {version_col}
        ORDER BY {version_col} DESC
        LIMIT {int(limit)}
        """
        return self.query(sql, database=db, ctas_approach=ctas_approach)