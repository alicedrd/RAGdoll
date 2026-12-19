import asyncio
import logging
from collections.abc import Sequence

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextUtilization,
    Faithfulness,
)
from sqlalchemy import func, select, update

from ragdoll.core.config import get_settings
from ragdoll.core.exceptions import MissingSettingsError
from ragdoll.core.sqldb import get_sessionmaker
from ragdoll.models.eval.eval_result import EvalResult
from ragdoll.models.registry.query_record import QueryRecord

from .ragas_evaluator import RagasEvaluator, evaluate_query
from .evaluator_embedding import get_evaluator_embedding
from .evaluator_llm import get_evaluator_llm

logger = logging.getLogger(__name__)

async def evaluate_query_list(
    queries: Sequence[QueryRecord],
    # nombres d'évaluations parallèles max
    max_concurrency: int = 1
) -> list[EvalResult]:
    """
    Evalue des traces
    et renvoie les résultats des métriques trace par trace.
    
    Pour paralléliser tout en restant dans les limites de quota,
    j'utilise un sémaphore (asyncio.Semaphore) pour limiter
    les évaluations concurrentes et introduire un délai.
    
    Comme j'ai codé ce projet en utilisant le Free Tier de l'API Gemini,
    c'était essentiel de brider la concurrence pour ne pouvoir
    ne serait-ce que lancer l'évaluation.
    
    J'aurais pu me contenter d'une évaluation séquentielle,
    mais c'était l'occasion pour moi de m'entraîner à la programmation concurrente,
    et ça rend le code adaptable si l'on utilise une API avec des quotas plus hauts.
    """
    
    evaluator = RagasEvaluator()
    
    # voir docstring
    # il n'y aura jamis plus que max_concurrency éval.s concurrentes
    semaphore = asyncio.Semaphore(max_concurrency)
    
    async def _bounded_concurrent_eval(query: QueryRecord) -> EvalResult:
        async with semaphore:
            res = await evaluator.evaluate_query(
                question=query.question,
                answer=query.answer,
                contexts=query.contexts
            )
            # n s de délai entre chaque de départ
            await asyncio.sleep(16.0)
            return res

    # on lance les éval.s en parallèle pour gagner du temps
    results = await asyncio.gather(*[
        _bounded_concurrent_eval(q) for q in queries
    ])
    return results


async def run_eval_from_db(max_rows: int = 50) -> None:
    """
    Lance l'évaluation des traces en DB qui n'ont pas encore été évaluées
    et MAJ les rows en DB pour y ajouter les métriques correspondant à chaque trace.
    """
    
    session = get_sessionmaker(get_settings().sql_db_url)()
    with session as db:
        queries = db.scalars(
            select(QueryRecord)
            # on évalue uniquement les traces qui n'ont jamais été évaluées
            .where(QueryRecord.evaluated_at.is_(None))
            # et on limite à n traces
            .limit(max_rows)
        ).all()

        if not queries:
            logger.info("[Ragas eval runner] No new query records to evaluate")
            return

        eval_results: list[EvalResult] = await evaluate_query_list(queries)
        for res in eval_results:
            db.execute(
                update(QueryRecord)
                # on MAJ ligne par ligne
                .where(QueryRecord.id == res.query_id)
                .values(**(
                    # pour inclure dans chaque trace les métriques
                    # qui correspondent
                    res.model_dump()
                    # et on ajoute evaluated_at 
                    # pour que les traces ne soient plus réévaluées 
                    # la prochaine fois
                    | {"evaluated_at": func.now()}
                ))
            )

        db.commit()
        logger.info(f"[Ragas eval runner] Evaluated {len(eval_results)} query records and updated DB.")

def main() -> None:
    asyncio.run(run_eval_from_db())

if __name__ == "__main__":
    main()
