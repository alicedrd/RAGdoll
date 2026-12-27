import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy import func, select, update

from ragdologist.core.config import get_settings
from ragdologist.core.exceptions import MissingSettingsError, TextQueryEvalError
from ragdologist.core.sqldb import get_sessionmaker
from ragdologist.evaluation.models.text_query_eval_result import TextQueryEvalResult
from ragdologist.models.registry.query_record import QueryRecord

from .ragas.diagnosis_ragas_evaluator import DiagnosisRagasEvaluator
from .ragas.evaluator_embedding import get_evaluator_embedding
from .ragas.evaluator_llm import get_evaluator_llm
from .ragas.text_ragas_evaluator import TextRagasEvaluator

logger = logging.getLogger(__name__)


def _build_evaluators() -> tuple[TextRagasEvaluator, DiagnosisRagasEvaluator]:
    """Instanciantes evaluator LLM and embeddings a single time for all evals."""
    
    settings = get_settings()

    if settings.ragas_llm is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if evaluator LLM settings are missing"
        )
    if settings.ragas_embedding is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if evaluator embedding model settings are missing"
        )

    eval_llm = get_evaluator_llm(settings.ragas_llm)
    eval_embeddings = get_evaluator_embedding(settings.ragas_embedding)

    return (
        TextRagasEvaluator(eval_llm=eval_llm, eval_embeddings=eval_embeddings),
        DiagnosisRagasEvaluator(eval_llm=eval_llm),
    )


async def evaluate_text_query_list(
    queries: Sequence[QueryRecord],
    evaluator: TextRagasEvaluator,
    max_concurrency: int = 1,
    delay_seconds: float = 16.0,
) -> list[TextQueryEvalResult]:
    """
    Evaluates a list of text queries (queries returning a string instead of an Incident Diagnosis),
    with concurrency and request frequency limit to fit lower API tiers. (I'm on Free Tier)
    """
    
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded_eval(query: QueryRecord) -> TextQueryEvalResult:
        if not query.answer:
            raise TextQueryEvalError(f"cannot evaluate text query {query.id} without its answer")
        async with semaphore:
            res = await evaluator.evaluate_text_query(
                question=query.question,
                answer=query.answer,
                contexts=query.contexts,
            )
            res.query_id = query.id
            await asyncio.sleep(delay_seconds)
            return res

    return await asyncio.gather(*[_bounded_eval(q) for q in queries])


async def run_eval_from_db(max_rows: int = 50) -> None:
    """Evaluates all queries recorded in DB that are not evaluated yet."""
    
    text_evaluator, _diagnosis_evaluator = _build_evaluators()

    session = get_sessionmaker(get_settings().sql_db_url)()
    with session as db:
        queries = db.scalars(
            select(QueryRecord)
            .where(QueryRecord.evaluated_at.is_(None))
            .limit(max_rows)
        ).all()

        if not queries:
            logger.info("[Ragas eval runner] No new query records to evaluate")
            return

        eval_results = await evaluate_text_query_list(
            queries=queries,
            evaluator=text_evaluator,
        )

        for res in eval_results:
            db.execute(
                update(QueryRecord)
                .where(QueryRecord.id == res.query_id)
                .values(**(res.model_dump() | {"evaluated_at": func.now()}))
            )

        db.commit()
        logger.info(
            f"[Ragas eval runner] Evaluated {len(eval_results)} query records and updated DB."
        )


def main() -> None:
    asyncio.run(run_eval_from_db())


if __name__ == "__main__":
    main()
