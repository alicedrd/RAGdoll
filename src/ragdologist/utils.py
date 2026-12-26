from dataclasses import asdict
from datetime import UTC, datetime, timezone
import re

def clean_name(name: str) -> str:
    name = re.sub(r"\s+", "_", name.strip())
    name = re.sub(r"[^a-zA-Z0-9_\.\-]", "", name)
    return name

def current_timestamp_str() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")