from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.models import (
    BackgroundLogRecord,
    ExpectedConstraints,
    GenerationMetadata,
    GoldenQueryRecord,
    GroundTruthRecord,
    IncidentLogRecord,
    LogPhase,
    QueryCategory,
    QueryDifficulty,
    RetrievalTag,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioGoldenQueries,
    ScenarioGroundTruths,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.stages.build_dataset import (
    DatasetBuildError,
    assemble_release,
    write_release,
)
from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.services.parser.logs.log_parser import parse_log_file


def _meta() -> GenerationMetadata:
    return GenerationMetadata(model="gemini-2.5-flash", prompt_version="v1.0", temperature=0.2)


def _make_bundle(idx: int, *, status: ReviewStatus = ReviewStatus.APPROVED):
    sid = f"scn-{idx:03d}"
    t0 = datetime(2026, 12, idx, 10, 0, 0, tzinfo=UTC)
    sc = Scenario(
        scenario_id=sid,
        title=f"Scenario {sid} title",
        description="Orders service encountered connection pool saturation against inventory-db.",
        category=ScenarioCategory.MULTI_SERVICE_FAILURE,
        complexity=ScenarioComplexity.SIMPLE,
        environment="prod",
        services=["orders-svc", "inventory-db"],
        incident_context="Traffic spike caused DB pool exhaustion.",
        expected_behavior="Graceful shedding under pressure.",
        temporal_pattern="Spike then recovery in ~15 min.",
        has_recovery=True,
        is_incident=True,
        review_status=status,
        generation_metadata=_meta(),
    )
    rid = f"inc-{sid}-001"
    logs = ScenarioIncidentLogs(
        scenario_id=sid,
        environment="prod",
        window_start=t0,
        window_end=t0 + timedelta(minutes=15),
        review_status=status,
        generation_metadata=_meta(),
        records=[
            IncidentLogRecord(
                record_id=rid,
                scenario_id=sid,
                environment="prod",
                phase=LogPhase.ERROR,
                event=LogEvent(
                    timestamp=t0 + timedelta(minutes=2),
                    service="orders-svc",
                    severity=LogSeverity.ERROR,
                    message=f"DB pool exhausted in {sid}",
                    metadata={"error_code": "POOL_TIMEOUT"},
                ),
            )
        ],
    )
    qid1 = f"q-{idx * 2 - 1:03d}"
    qid2 = f"q-{idx * 2:03d}"
    queries = ScenarioGoldenQueries(
        scenario_id=sid,
        review_status=status,
        generation_metadata=_meta(),
        queries=[
            GoldenQueryRecord(
                query_id=qid1,
                scenario_id=sid,
                question=f"What caused failure in {sid}?",
                category=QueryCategory.ROOT_CAUSE,
                difficulty=QueryDifficulty.EASY,
                tags=[RetrievalTag.SEMANTIC],
            ),
            GoldenQueryRecord(
                query_id=qid2,
                scenario_id=sid,
                question=f"Which commit caused {sid}?",
                category=QueryCategory.INSUFFICIENT_EVIDENCE,
                difficulty=QueryDifficulty.HARD,
                tags=[RetrievalTag.INSUFFICIENT_EVIDENCE],
            ),
        ],
    )
    gts = ScenarioGroundTruths(
        scenario_id=sid,
        review_status=status,
        generation_metadata=_meta(),
        ground_truths=[
            GroundTruthRecord(
                query_id=qid1,
                scenario_id=sid,
                relevant_record_ids=[rid],
                expected_findings=[f"Pool exhausted in {sid}."],
                expected_affected_services=["orders-svc"],
                expected_constraints=ExpectedConstraints(metadata_filters={"environment": "prod"}),
                expected_insufficient_evidence=False,
            ),
            GroundTruthRecord(
                query_id=qid2,
                scenario_id=sid,
                relevant_record_ids=[],
                expected_findings=["No commit SHA recorded."],
                expected_affected_services=[],
                expected_insufficient_evidence=True,
            ),
        ],
    )
    return sc, logs, queries, gts


def _make_bg() -> list[BackgroundLogRecord]:
    return [
        BackgroundLogRecord(
            record_id="bg-0001",
            environment="prod",
            category="healthcheck",
            template_id="hc-ok",
            event=LogEvent(
                timestamp=datetime(2026, 12, 1, 0, 5, 0, tzinfo=UTC),
                service="api-gateway",
                severity=LogSeverity.INFO,
                message="Healthcheck passed for api-gateway",
                metadata={"status_code": 200},
            ),
        )
    ]


def test_assemble_release_splits_by_scenario_and_excludes_unapproved(tmp_path: Path):
    bundles = [_make_bundle(i) for i in range(1, 6)]
    unapproved = _make_bundle(6, status=ReviewStatus.PENDING)

    corpus, golden, used_sc, manifest = assemble_release(
        version="v1",
        scenarios=[*(b[0] for b in bundles), unapproved[0]],
        incident_logs=[*(b[1] for b in bundles), unapproved[1]],
        background_logs=_make_bg(),
        queries=[*(b[2] for b in bundles), unapproved[2]],
        ground_truths=[*(b[3] for b in bundles), unapproved[3]],
        split_seed=42,
        test_ratio=0.4,
    )

    assert len(used_sc) == 5
    assert manifest.counts["scenarios"] == 5
    assert manifest.counts["queries"] == 10
    assert manifest.counts["incident_logs"] == 5
    assert manifest.counts["background_logs"] == 1
    assert manifest.counts["total_corpus_logs"] == 6

    # Ensure zero scenario leakage across dev/test splits
    assert set(manifest.splits.keys()) == {"dev", "test"}
    assert set(manifest.splits["dev"]).isdisjoint(set(manifest.splits["test"]))
    assert len(manifest.splits["test"]) == 2
    assert len(manifest.splits["dev"]) == 3

    # Every query from the same scenario lands in the same split
    sid_to_split = {r.scenario_id: r.split for r in golden}
    for r in golden:
        assert r.split == sid_to_split[r.scenario_id]
        assert r.expected_graph is None

    # Written corpus.jsonl must be 100% parseable by existing parse_log_file()
    release_dir = write_release(
        tmp_path / "v1",
        corpus=corpus,
        golden_records=golden,
        scenarios=used_sc,
        manifest=manifest,
    )
    parsed = parse_log_file((release_dir / "corpus.jsonl").read_text(encoding="utf-8"))
    assert parsed.nb_accepted == 6
    assert parsed.nb_rejected == 0

    with pytest.raises(DatasetBuildError, match="already exists"):
        write_release(
            tmp_path / "v1",
            corpus=corpus,
            golden_records=golden,
            scenarios=used_sc,
            manifest=manifest,
        )


def test_assemble_release_rejects_missing_relevant_record_id():
    sc, logs, qs, gts = _make_bundle(1)
    bad_gt = gts.ground_truths[0].model_copy(update={"relevant_record_ids": ["inc-scn-999-001"]})
    bad_gts = gts.model_copy(update={"ground_truths": [bad_gt, gts.ground_truths[1]]})

    with pytest.raises(DatasetBuildError, match="missing record_id"):
        assemble_release(
            version="v1",
            scenarios=[sc],
            incident_logs=[logs],
            background_logs=[],
            queries=[qs],
            ground_truths=[bad_gts],
        )


def test_cli_build_help():
    runner = CliRunner()
    res = runner.invoke(root_app, ["eval", "build", "--help"])
    assert res.exit_code == 0
    assert "--version" in res.output
    assert "--test-ratio" in res.output
    assert "--val-ratio" not in res.output


def test_cli_eval_commands_help():
    runner = CliRunner()
    res_ret = runner.invoke(root_app, ["eval", "retrieval", "--help"])
    assert res_ret.exit_code == 0
    assert "--release" in res_ret.output
    assert "--split" in res_ret.output
    assert "--rrf-k" in res_ret.output

    res_diag = runner.invoke(root_app, ["eval", "diagnosis", "--help"])
    assert res_diag.exit_code == 0
    assert "--release" in res_diag.output
    assert "--split" in res_diag.output
    assert "--use-agent" in res_diag.output
    assert "--skip-ragas" in res_diag.output
    assert "--max-queries" in res_diag.output
