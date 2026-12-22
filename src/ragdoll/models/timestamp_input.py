
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BeforeValidator


def parse_timestamp(value: object) -> object:
    if isinstance(value, str):
        raw = value.strip()
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as e:
            raise ValueError(
                f"Invalid timestamp string {value!r}: expected ISO 8601 format"
            ) from e

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)

        return dt.timestamp()

    return value

TimestampInput = Annotated[float | None, BeforeValidator(parse_timestamp)]