from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class AthenaConfig:
    """
    Central config for Athena access.
    """
    workgroup: str
    databases: Dict[str, str] = field(default_factory=lambda: {
        "bronze": "hh_dev_bronze",
        "silver": "hh_dev_silver",
        "gold": "hh_dev_gold",
    })
    # Prefer safe default: avoid CTAS unless explicitly requested.
    ctas_approach_default: bool = False


@dataclass
class TableRegistry:
    """
    Maps friendly aliases -> (tier, glue_table_name).
    Example:
        aliases = {"sw_clients": ("silver", "sw_clients")}
    """
    aliases: Dict[str, Tuple[str, str]] = field(default_factory=dict)

    def resolve(self, table: str, tier: Optional[str] = None) -> Tuple[str, str]:
        """
        Returns (tier, glue_table_name).
        """
        if table in self.aliases:
            t_tier, glue_table = self.aliases[table]
            return (tier or t_tier), glue_table
        if tier is None:
            raise ValueError(
                f"Unknown table alias '{table}'. Provide tier='bronze'|'silver'|'gold' "
                f"or register the alias in TableRegistry."
            )
        return tier, table