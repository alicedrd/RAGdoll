### Synthetic log corpus generation script.
# The generation is made to be reproducible (it uses the seed given in arguments), and combines:
# - Incident events loaded from a JSONL file
# - Synthetic healty log events (identifies noise-XXXX)
# - Synthetic hard negatives written using a JSON template file

import argparse
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ragdoll.services.parser.logs.log_event_normalize import normalize_timestamp
from ragdoll.types import JsonValue

HEALTHY_SERVICES: tuple[str, ...] = (
    "api-gateway",
    "auth-api",
    "payment-gateway",
    "orders-svc",
    "inventory-db",
    "notification-svc",
    "search-indexer",
    "shipping-svc",
    "catalog-svc",
    "analytics-svc",
    "recommendation-svc",
    "webhook-svc",
)

ENVIRONMENTS: tuple[str, ...] = ("prod", "prod", "prod", "staging", "dev")

# ---------------------------------------------------------------------------
# Configuration & Validation Errors
# ---------------------------------------------------------------------------


class CorpusGenerationError(RuntimeError):
    """Raised when input files or generated events fail validation."""


@dataclass(frozen=True)
class CorpusConfig:
    incidents_path: Path = Path("incidents.jsonl")
    golden_dataset_path: Path = Path("golden_dataset.json")
    hard_negatives_path: Path = Path("hard_negatives.json")
    output_path: Path = Path("corpus.jsonl")
    total_logs: int = 500
    hard_negative_ratio: float = 0.15
    seed: int = 42
    window_start: datetime = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
    window_end: datetime = datetime(2026, 12, 20, 23, 59, 59, tzinfo=UTC)

    def validate(self) -> None:
        if not self.incidents_path.is_file():
            raise CorpusGenerationError(f"Incidents file not found: {self.incidents_path}")
        if not self.golden_dataset_path.is_file():
            raise CorpusGenerationError(f"Golden dataset file not found: {self.golden_dataset_path}")
        if not self.hard_negatives_path.is_file():
            raise CorpusGenerationError(f"Hard negative templates file not found: {self.hard_negatives_path}")
        if self.total_logs < 1:
            raise CorpusGenerationError("total_logs must be >= 1")
        if not (0.0 <= self.hard_negative_ratio <= 0.8):
            raise CorpusGenerationError("hard_negative_ratio must be in [0.0, 0.8]")
        if self.window_start >= self.window_end:
            raise CorpusGenerationError("window_start must be strictly before window_end")


# ---------------------------------------------------------------------------
# Canonical Timestamp & Schema Helpers
# ---------------------------------------------------------------------------

def format_iso_utc(dt: datetime) -> str:
    """Format a datetime as canonical UTC ISO-8601 ending with 'Z'."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def random_timestamp(
    rng: random.Random,
    start: datetime,
    end: datetime,
) -> str:
    """Draw a random UTC timestamp within [start, end]."""
    delta_seconds = int((end - start).total_seconds())
    offset = rng.randint(0, max(delta_seconds, 0))
    return format_iso_utc(start + timedelta(seconds=offset))


def build_canonical_event(
    record_id: str,
    timestamp: str,
    service: str,
    environment: str,
    severity: str,
    message: str,
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an event using the canonical corpus schema without None values."""
    clean_attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    return {
        "record_id": record_id,
        "timestamp": timestamp,
        "service": service,
        "environment": environment,
        "severity": severity,
        "message": message,
        "attributes": clean_attrs,
    }


# ---------------------------------------------------------------------------
# Input Loading & Anchor Preservation
# ---------------------------------------------------------------------------


def load_anchors(path: Path) -> list[dict[str, Any]]:
    """Load anchor incident logs verbatim without altering content, IDs, or timestamps."""
    anchors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusGenerationError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc

            record_id = event.get("record_id")
            timestamp = event.get("timestamp")
            if not isinstance(record_id, str) or not record_id:
                raise CorpusGenerationError(
                    f"Missing or invalid record_id on line {line_no} of {path}"
                )
            if record_id in seen_ids:
                raise CorpusGenerationError(
                    f"Duplicate anchor record_id '{record_id}' in {path}"
                )
            if not isinstance(timestamp, str):
                raise CorpusGenerationError(
                    f"Missing or invalid timestamp for anchor '{record_id}'"
                )
            normalize_timestamp(timestamp)
            seen_ids.add(record_id)
            anchors.append(event)

    if not anchors:
        raise CorpusGenerationError(f"No anchor events found in {path}")
    return anchors


def load_json(path: Path) -> list[dict[str, Any]]:
    """Load golden dataset queries and validate structure."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise CorpusGenerationError(f"{path} must be a non-empty JSON list")
    return data


def validate_golden_references(
    anchors: Sequence[dict[str, Any]],
    queries: Sequence[dict[str, Any]],
) -> None:
    """Ensure every relevant_record_id in golden_dataset.json exists in anchors."""
    anchor_ids = {e["record_id"] for e in anchors}
    for q in queries:
        qid = q.get("query_id", "<unknown>")
        rel_ids = q.get("relevant_record_ids", [])
        if not rel_ids:
            raise CorpusGenerationError(f"Query '{qid}' has empty relevant_record_ids")
        for rid in rel_ids:
            if rid not in anchor_ids:
                raise CorpusGenerationError(
                    f"Query '{qid}' references missing anchor record_id '{rid}'"
                )


# ---------------------------------------------------------------------------
# Healthy Traffic Generator
# ---------------------------------------------------------------------------


def generate_healthy_traffic(
    count: int,
    rng: random.Random,
    window_start: datetime,
    window_end: datetime,
    reserved_ids: set[str],
) -> list[dict[str, Any]]:
    """Generate varied, realistic healthy production/staging/dev logs."""
    events: list[dict[str, Any]] = []
    seq = 1

    while len(events) < count:
        record_id = f"noise-{seq:04d}"
        seq += 1
        if record_id in reserved_ids:
            continue

        ts = random_timestamp(rng, window_start, window_end)
        service = rng.choice(HEALTHY_SERVICES)
        env = rng.choice(ENVIRONMENTS)
        req_id = f"req-{rng.randint(10000, 99999)}"
        latency_ms = round(rng.uniform(4.0, 140.0), 1)
        category = rng.choice(
            ("healthcheck", "http", "maintenance", "backup", "connection", "operation")
        )

        if category == "healthcheck":
            severity = "INFO"
            message = f"Healthcheck successful for {service} (upstream OK)"
            attrs: dict[str, Any] = {"status_code": 200, "latency_ms": latency_ms}
        elif category == "http":
            endpoint = rng.choice(
                ("/v1/orders", "/v1/products", "/v1/auth/session", "/v1/search", "/v1/health")
            )
            method = rng.choice(("GET", "POST"))
            code = 201 if method == "POST" else 200
            severity = "INFO"
            message = f"{method} {endpoint} returned {code} OK"
            attrs = {"status_code": code, "latency_ms": latency_ms, "request_id": req_id}
        elif category == "maintenance":
            job = rng.choice(
                ("cache cleanup", "log rotation", "routine vacuum", "index compaction")
            )
            severity = "INFO"
            message = f"Maintenance job completed cleanly: {job}"
            attrs = {"duration_s": round(rng.uniform(1.2, 45.0), 1)}
        elif category == "backup":
            severity = "INFO"
            message = f"Scheduled backup snapshot uploaded for {service}"
            attrs = {"size_mb": rng.randint(120, 4200), "checksum_verified": True}
        elif category == "connection":
            severity = "INFO"
            message = f"Connection established and authenticated to {service} pool"
            attrs = {"pool_active": rng.randint(2, 14), "latency_ms": latency_ms}
        else:
            severity = "INFO"
            message = rng.choice(
                (
                    "Batch job finished with 0 discrepancies",
                    "User session refreshed successfully",
                    "Metrics heartbeat emitted to collector",
                    "Configuration reload completed without errors",
                    "Push notification latency nominal",
                )
            )
            attrs = {"request_id": req_id, "latency_ms": latency_ms}

        events.append(
            build_canonical_event(
                record_id=record_id,
                timestamp=ts,
                service=service,
                environment=env,
                severity=severity,
                message=message,
                attributes=attrs,
            )
        )

    return events


# ---------------------------------------------------------------------------
# Hard Negatives Generator & Contamination Guard
# --------------------------------------------------------------------------

def _matches_query_filters(event: dict[str, Any], query: dict[str, Any]) -> bool:
    """Return True if an event falls inside BOTH metadata_filters and time bounds."""
    filters = query.get("metadata_filters") or {}
    if filters:
        for key, expected in filters.items():
            if key == "env":
                actual = event.get("environment")
            elif key == "service":
                actual = event.get("service")
            else:
                actual = event.get("attributes", {}).get(key)
            if actual != expected:
                return False

    start_raw = query.get("start_time")
    end_raw = query.get("end_time")
    if start_raw or end_raw:
        ev_dt = normalize_timestamp(event["timestamp"])
        if start_raw and ev_dt < normalize_timestamp(start_raw):
            return False
        if end_raw and ev_dt > normalize_timestamp(end_raw):
            return False

    return True


def is_safe_hard_negative(
    event: dict[str, Any],
    queries: Sequence[dict[str, Any]],
) -> bool:
    """Ensure a hard negative cannot collide with a golden query's exact filter + window.

    If a query has both metadata_filters and a temporal window, the hard negative
    must NOT satisfy both simultaneously.
    """
    for q in queries:
        has_filters = bool(q.get("metadata_filters"))
        has_window = bool(q.get("start_time") or q.get("end_time"))
        if has_filters and has_window and _matches_query_filters(event, q):
            return False
    return True


def generate_hard_negatives(
    templates: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    window_start: datetime,
    window_end: datetime,
    queries: Sequence[dict[str, Any]],
    reserved_ids: set[str],
) -> list[dict[str, Any]]:
    """Generate lexically close but non-relevant hard negative events."""
    events: list[dict[str, Any]] = []
    seq = 1
    attempts = 0
    max_attempts = max(count * 10, 50)

    while len(events) < count and attempts < max_attempts:
        attempts += 1
        tpl = rng.choice(templates)
        shifted_start = window_start + timedelta(days=tpl["offset_days"])
        shifted_end = window_end + timedelta(days=tpl["offset_days"])
        ts = random_timestamp(rng, shifted_start, shifted_end)

        record_id = f"hn-{seq:04d}"
        if record_id in reserved_ids:
            seq += 1
            continue

        candidate = build_canonical_event(
            record_id=record_id,
            timestamp=ts,
            service=tpl["service"],
            environment=tpl["environment"],
            severity=tpl["severity"],
            message=tpl["message"],
            attributes=dict(tpl["attributes"]),
        )
        if not is_safe_hard_negative(candidate, queries):
            continue

        events.append(candidate)
        seq += 1
        
    
    if len(events) != count:
        raise CorpusGenerationError(
            f"Unable to generate requested hard negatives: "
            f"{len(events)}/{count}"
        )

    return events


# ---------------------------------------------------------------------------
# Assembly, Validation & Export
# ---------------------------------------------------------------------------


def assemble_corpus(
    anchors: Sequence[dict[str, Any]],
    healthy_logs: Sequence[dict[str, Any]],
    hard_negatives: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge all event sources, verify record_id uniqueness, and sort chronologically."""
    merged = list(anchors) + list(healthy_logs) + list(hard_negatives)
    seen_ids: set[str] = set()
    for event in merged:
        rid = event["record_id"]
        if rid in seen_ids:
            raise CorpusGenerationError(f"Duplicate record_id detected during assembly: {rid}")
        seen_ids.add(rid)

    merged.sort(key=lambda e: normalize_timestamp(e["timestamp"]))
    return merged


def write_jsonl(path: Path, events: Iterable[dict[str, Any]]) -> None:
    """Write events to a UTF-8 JSONL file without leaking relevance labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def run(config: CorpusConfig) -> dict[str, JsonValue]:
    """Execute the full corpus generation pipeline."""
    config.validate()
    rng = random.Random(config.seed)

    anchors = load_anchors(config.incidents_path)
    queries = load_json(config.golden_dataset_path)
    hard_negatives = load_json(config.hard_negatives_path)
    validate_golden_references(anchors, queries)

    if config.total_logs < len(anchors):
        raise CorpusGenerationError(f"total_logs ({config.total_logs}) cannot be smaller than anchor count ({len(anchors)})")

    remaining = config.total_logs - len(anchors)
    n_hard_negatives = round(remaining * config.hard_negative_ratio)
    n_healthy = remaining - n_hard_negatives

    reserved_ids = {e["record_id"] for e in anchors}

    healthy_logs = generate_healthy_traffic(
        count=n_healthy,
        rng=rng,
        window_start=config.window_start,
        window_end=config.window_end,
        reserved_ids=reserved_ids,
    )
    hard_negatives = generate_hard_negatives(
        templates=hard_negatives,
        count=n_hard_negatives,
        rng=rng,
        window_start=config.window_start,
        window_end=config.window_end,
        queries=queries,
        reserved_ids=reserved_ids,
    )

    corpus = assemble_corpus(anchors, healthy_logs, hard_negatives)
    
    if len(corpus) != config.total_logs:
        raise CorpusGenerationError(
            f"Expected {config.total_logs} logs, got {len(corpus)}"
        )    

    write_jsonl(config.output_path, corpus)

    return {
        "anchors": len(anchors),
        "healthy": len(healthy_logs),
        "hard_negatives": len(hard_negatives),
        "total": len(corpus),
        "seed": config.seed,
        "window_start": format_iso_utc(config.window_start),
        "window_end": format_iso_utc(config.window_end),
        "generation_success": True,
    }


def parse_args() -> CorpusConfig:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible JSONL evaluation corpus for RAGdologist."
    )
    parser.add_argument("--incidents", type=Path, default=Path("incidents.jsonl"))
    parser.add_argument("--golden", type=Path, default=Path("golden_dataset.json"))
    parser.add_argument("--hard-negatives", type=Path, default=Path("hard_negatives.json"))
    parser.add_argument("--output", type=Path, default=Path("corpus.jsonl"))
    parser.add_argument("--total", type=int, default=500, dest="total_logs")
    parser.add_argument("--hard-negative-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return CorpusConfig(
        incidents_path=args.incidents,
        golden_dataset_path=args.golden,
        hard_negatives_path=args.hard_negatives,
        output_path=args.output,
        total_logs=args.total_logs,
        hard_negative_ratio=args.hard_negative_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    stats = run(parse_args())
    print("Synthetic corpus generated successfully!")
    print(json.dumps(stats, indent=2))
