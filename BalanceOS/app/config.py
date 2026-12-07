import os
import re
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

FEATURES_TABLE = os.getenv("FEATURES_TABLE", "public.digital_behavior_clean")
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "models")))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TARGET_COLUMN = "wellbeing_category_encoded"
RAW_TARGET_COLUMN = "wellbeing_category"
ID_COLUMN = "source_id"
TIMESTAMP_COLUMN = "timestamp"

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def quote_table_name(table_name: str) -> str:
    """Validate and quote a one- or two-part PostgreSQL table name."""
    parts = table_name.split(".")
    if len(parts) == 1:
        parts.insert(0, "public")
    if len(parts) != 2 or not all(_IDENTIFIER.fullmatch(part) for part in parts):
        raise ValueError(
            "FEATURES_TABLE must be a simple table name or schema.table, "
            "for example public.digital_behavior_clean."
        )
    return ".".join(f'"{part}"' for part in parts)


def split_table_name(table_name: str) -> tuple[str, str]:
    parts = table_name.split(".")
    if len(parts) == 1:
        parts.insert(0, "public")
    if len(parts) != 2 or not all(_IDENTIFIER.fullmatch(part) for part in parts):
        raise ValueError("Invalid FEATURES_TABLE setting.")
    return parts[0], parts[1]