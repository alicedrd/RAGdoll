import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel, Field

from ragdologist.evaluation.benchmark_gen.io import (
    load_all_ground_truths,
    load_all_incident_logs,
    load_all_queries,
    load_all_scenarios,
)
from ragdologist.evaluation.benchmark_gen.models import (
    BackgroundLogRecord,
    BackgroundLogsMetadata,
    ReviewStatus,
    Scenario,
    ScenarioGoldenQueries,
    ScenarioGroundTruths,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_background_logs import (
    DEFAULT_BACKGROUND_LOGS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_ground_truths import (
    DEFAULT_GROUND_TRUTHS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    DEFAULT_INCIDENT_LOGS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_queries import (
    DEFAULT_QUERIES_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
)
from ragdologist.evaluation.models.golden_benchmark_record import (
    GoldenBenchmarkRecord,
    GoldenExpectedConstraints,
)
from ragdologist.services.parser.logs.log_event_normalize import normalize_timestamp

DEFAULT_RELEASES_DIR = Path("evaluation/benchmark/data/releases")
DEFAULT_SPLIT_SEED = 42
DEFAULT_TEST_RATIO = 0.3


class DatasetBuildError(RuntimeError):
    """Raised when benchmark release assembly or cross-reference checks fail."""


class ReleaseManifest(BaseModel):
    schema_version: str = "1.0"
    version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    split_seed: int
    test_ratio: float
    counts: dict[str, Any]
    splits: dict[str, list[str]]
    background_metadata: dict[str, Any] | None = None


def _load_background_logs(background_dir: Path) -> tuple[list[BackgroundLogRecord], BackgroundLogsMetadata | None]:
    jsonl_path = background_dir / "background.jsonl"
    if not jsonl_path.is_file():
        return [], None
    records: list[BackgroundLogRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(BackgroundLogRecord.model_validate_json(line))
    meta_path = background_dir / "metadata.json"
    meta = (
        BackgroundLogsMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if meta_path.is_file()
        else None
    )
    return records, meta


def _split_scenario_ids(
    scenario_ids: Sequence[str],
    *,
    seed: int,
    test_ratio: float,
) -> dict[str, str]:
    if not (0.0 <= test_ratio < 1.0):
        raise DatasetBuildError("test_ratio must be in [0.0, 1.0)")

    ordered = sorted(scenario_ids)
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_test = round(n * test_ratio) if n >= 2 and test_ratio > 0 else 0
    if n_test >= n and n > 0:
        n_test = n - 1

    return {
        sid: ("test" if idx < n_test else "dev")
        for idx, sid in enumerate(ordered)
    }


def _event_to_corpus_row(
    *,
    record_id: str,
    environment: str,
    event_timestamp: datetime | None,
    service: str | None,
    severity: str | None,
    message: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Serialize a log record into flat canonical JSONL compatible with log_parser/log_serializer."""
    ts = normalize_timestamp(event_timestamp).strftime("%Y-%m-%dT%H:%M:%SZ")
    row: dict[str, Any] = {
        "record_id": record_id,
        "timestamp": ts,
        "service": service,
        "severity": severity,
        "message": message,
        "environment": environment,
    }
    for key, val in metadata.items():
        if key not in row:
            row[key] = val
    return row


def assemble_release(
    *,
    version: str,
    scenarios: Sequence[Scenario],
    incident_logs: Sequence[ScenarioIncidentLogs],
    background_logs: Sequence[BackgroundLogRecord],
    queries: Sequence[ScenarioGoldenQueries],
    ground_truths: Sequence[ScenarioGroundTruths],
    background_metadata: BackgroundLogsMetadata | None = None,
    split_seed: int = DEFAULT_SPLIT_SEED,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> tuple[list[dict[str, Any]], list[GoldenBenchmarkRecord], list[Scenario], ReleaseManifest]:
    """Assemble and validate a reproducible benchmark release from approved artifacts."""
    approved_scenarios = {
        s.scenario_id: s for s in scenarios if s.review_status == ReviewStatus.APPROVED
    }
    approved_logs = {
        item.scenario_id: item
        for item in incident_logs
        if item.review_status == ReviewStatus.APPROVED
    }
    approved_queries = {
        item.scenario_id: item
        for item in queries
        if item.review_status == ReviewStatus.APPROVED
    }
    approved_gts = {
        item.scenario_id: item
        for item in ground_truths
        if item.review_status == ReviewStatus.APPROVED
    }

    eligible_ids = sorted(
        set(approved_scenarios)
        & set(approved_logs)
        & set(approved_queries)
        & set(approved_gts)
    )
    if not eligible_ids:
        raise DatasetBuildError(
            "No scenarios have approved artifacts across all required stages (1, 2, 4, 5)."
        )

    # 1. Assemble corpus & verify record_id uniqueness
    corpus_rows: list[tuple[datetime, dict[str, Any]]] = []
    seen_record_ids: set[str] = set()
    incident_log_count = 0

    for sid in eligible_ids:
        for rec in approved_logs[sid].records:
            if rec.record_id in seen_record_ids:
                raise DatasetBuildError(f"Duplicate record_id detected: {rec.record_id}")
            seen_record_ids.add(rec.record_id)
            ev = rec.event
            ts = normalize_timestamp(ev.timestamp)
            row = _event_to_corpus_row(
                record_id=rec.record_id,
                environment=rec.environment,
                event_timestamp=ts,
                service=ev.service,
                severity=ev.severity.value if ev.severity else None,
                message=ev.message,
                metadata=ev.metadata,
            )
            corpus_rows.append((ts, row))
            incident_log_count += 1

    for rec in background_logs:
        if rec.record_id in seen_record_ids:
            raise DatasetBuildError(f"Duplicate record_id detected: {rec.record_id}")
        seen_record_ids.add(rec.record_id)
        ev = rec.event
        ts = normalize_timestamp(ev.timestamp)
        row = _event_to_corpus_row(
            record_id=rec.record_id,
            environment=rec.environment,
            event_timestamp=ts,
            service=ev.service,
            severity=ev.severity.value if ev.severity else None,
            message=ev.message,
            metadata=ev.metadata,
        )
        corpus_rows.append((ts, row))

    corpus_rows.sort(key=lambda pair: pair[0])
    corpus = [row for _, row in corpus_rows]

    # 2. Split by scenario_id (never by query_id) to prevent leakage
    split_map = _split_scenario_ids(
        eligible_ids,
        seed=split_seed,
        test_ratio=test_ratio,
    )

    # 3. Assemble golden dataset records & verify cross-references
    golden_records: list[GoldenBenchmarkRecord] = []
    seen_query_ids: set[str] = set()
    for sid in eligible_ids:
        q_by_id = {q.query_id: q for q in approved_queries[sid].queries}
        gt_by_id = {g.query_id: g for g in approved_gts[sid].ground_truths}

        if set(q_by_id) != set(gt_by_id):
            raise DatasetBuildError(
                f"Query/ground-truth mismatch for {sid}: "
                f"queries={sorted(q_by_id)}, ground_truths={sorted(gt_by_id)}"
            )

        for q in approved_queries[sid].queries:
            if q.query_id in seen_query_ids:
                raise DatasetBuildError(f"Duplicate query_id detected: {q.query_id}")
            seen_query_ids.add(q.query_id)

            gt = gt_by_id[q.query_id]
            missing_rids = sorted(set(gt.relevant_record_ids) - seen_record_ids)
            if missing_rids:
                raise DatasetBuildError(
                    f"Query {q.query_id} references missing record_id(s) in corpus: "
                    f"{', '.join(missing_rids)}"
                )

            c = gt.expected_constraints
            golden_records.append(
                GoldenBenchmarkRecord(
                    query_id=q.query_id,
                    scenario_id=sid,
                    split=split_map[sid],
                    question=q.question,
                    category=q.category.value,
                    difficulty=q.difficulty.value,
                    tags=[t.value for t in q.tags],
                    expected_constraints=GoldenExpectedConstraints(
                        metadata_filters=dict(c.metadata_filters),
                        start_time=c.start_time,
                        end_time=c.end_time,
                    ),
                    relevant_record_ids=list(gt.relevant_record_ids),
                    expected_findings=list(gt.expected_findings),
                    expected_affected_services=list(gt.expected_affected_services),
                    expected_insufficient_evidence=gt.expected_insufficient_evidence,
                    expected_graph=None,
                )
            )

    splits_by_name: dict[str, list[str]] = {"dev": [], "test": []}
    for sid, split_name in split_map.items():
        splits_by_name[split_name].append(sid)
    for split_name in splits_by_name:
        splits_by_name[split_name].sort()

    queries_per_split = {
        name: sum(1 for r in golden_records if r.split == name)
        for name in ("dev", "test")
    }
    manifest = ReleaseManifest(
        version=version,
        split_seed=split_seed,
        test_ratio=test_ratio,
        counts={
            "scenarios": len(eligible_ids),
            "queries": len(golden_records),
            "queries_by_split": queries_per_split,
            "incident_logs": incident_log_count,
            "background_logs": len(background_logs),
            "total_corpus_logs": len(corpus),
        },
        splits=splits_by_name,
        background_metadata=(
            background_metadata.model_dump(mode="json") if background_metadata else None
        ),
    )
    used_scenarios = [approved_scenarios[sid] for sid in eligible_ids]
    return corpus, golden_records, used_scenarios, manifest


def write_release(
    output_dir: Path,
    *,
    corpus: Sequence[dict[str, Any]],
    golden_records: Sequence[GoldenBenchmarkRecord],
    scenarios: Sequence[Scenario],
    manifest: ReleaseManifest,
    overwrite: bool = False,
) -> Path:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise DatasetBuildError(
            f"Release directory already exists and is non-empty: {output_dir}. "
            "Pass --overwrite to replace it."
        )
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in corpus:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (output_dir / "golden_dataset.jsonl").open("w", encoding="utf-8") as f:
        for rec in golden_records:
            f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    for split_name in ("dev", "test"):
        split_recs = [r for r in golden_records if r.split == split_name]
        with (splits_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for rec in split_recs:
                f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    (output_dir / "scenarios.json").write_text(
        json.dumps([s.model_dump(mode="json") for s in scenarios], indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_dir


def run(
    version: Annotated[
        str,
        typer.Option("--version", "-v", help="Release version identifier (e.g., v1)."),
    ] = "v1",
    scenarios_dir: Annotated[
        Path,
        typer.Option("--scenarios-dir", help="Directory containing Stage 1 scenario JSON files."),
    ] = DEFAULT_SCENARIOS_DIR,
    incident_logs_dir: Annotated[
        Path,
        typer.Option("--incident-logs-dir", help="Directory containing Stage 2 incident log JSON files."),
    ] = DEFAULT_INCIDENT_LOGS_DIR,
    background_logs_dir: Annotated[
        Path,
        typer.Option("--background-logs-dir", help="Directory containing Stage 3 background log outputs."),
    ] = DEFAULT_BACKGROUND_LOGS_DIR,
    queries_dir: Annotated[
        Path,
        typer.Option("--queries-dir", help="Directory containing Stage 4 query JSON files."),
    ] = DEFAULT_QUERIES_DIR,
    ground_truths_dir: Annotated[
        Path,
        typer.Option("--ground-truths-dir", help="Directory containing Stage 5 ground truth JSON files."),
    ] = DEFAULT_GROUND_TRUTHS_DIR,
    releases_dir: Annotated[
        Path,
        typer.Option("--releases-dir", help="Root directory for versioned benchmark releases."),
    ] = DEFAULT_RELEASES_DIR,
    split_seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for deterministic scenario_id splitting."),
    ] = DEFAULT_SPLIT_SEED,
    test_ratio: Annotated[
        float,
        typer.Option("--test-ratio", min=0.0, max=0.9, help="Fraction of scenarios assigned to held-out test split."),
    ] = DEFAULT_TEST_RATIO,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite an existing release directory."),
    ] = False,
) -> None:
    """Assemble approved benchmark artifacts into a versioned release split into dev/test by scenario_id."""
    scenarios = load_all_scenarios(scenarios_dir)
    incident_logs = load_all_incident_logs(incident_logs_dir)
    background_logs, background_meta = _load_background_logs(background_logs_dir)
    queries = load_all_queries(queries_dir)
    ground_truths = load_all_ground_truths(ground_truths_dir)

    corpus, golden_records, used_scenarios, manifest = assemble_release(
        version=version,
        scenarios=scenarios,
        incident_logs=incident_logs,
        background_logs=background_logs,
        queries=queries,
        ground_truths=ground_truths,
        background_metadata=background_meta,
        split_seed=split_seed,
        test_ratio=test_ratio,
    )
    release_path = write_release(
        releases_dir / version,
        corpus=corpus,
        golden_records=golden_records,
        scenarios=used_scenarios,
        manifest=manifest,
        overwrite=overwrite,
    )
    typer.echo(f"Built benchmark release '{version}' -> {release_path}")
    typer.echo(
        f"  scenarios={manifest.counts['scenarios']} | "
        f"queries={manifest.counts['queries']} ({manifest.counts['queries_by_split']}) | "
        f"corpus_logs={manifest.counts['total_corpus_logs']} "
        f"(inc={manifest.counts['incident_logs']}, bg={manifest.counts['background_logs']})"
    )
