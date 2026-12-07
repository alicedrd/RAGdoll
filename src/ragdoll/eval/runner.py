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
from ragdoll.models.registry.queryrecord import QueryRecord

from .evaluator_embedding import get_evaluator_embedding
from .evaluator_llm import get_evaluator_llm

logger = logging.getLogger(__name__)


async def evaluate_query(
    query: QueryRecord,
    # faithfulness : tout ce que le LLM a écrit dans sa réponse provient bien des extraits ?
    faithfulness: Faithfulness,
    # context utilization : parmi tous les extraits récup par le retriever, 
    # lesquels ont vraiment servi à produire la réponse, et est-ce qu'ils étaient
    # bien placés en tête de classement ?
    context_utilization: ContextUtilization,
    # answer relevancy : la réponse répond-elle directement 
    # et complètement à la question posée ?
    answer_relevancy: AnswerRelevancy,
) -> EvalResult:
    """
    Evalue une trace et renvoie un objet EvalResult contenant le résultat des métriques.
    """
    logger.info(f"[Ragas query eval] Sending eval requests for query id {query.id}")
    
    faith_result, context_prec_result, relevancy_result = await asyncio.gather(
        faithfulness.ascore(
            user_input=query.question,
            response=query.answer,
            retrieved_contexts=query.contexts,
        ),
        context_utilization.ascore(
            user_input=query.question, 
            response=query.answer,
            retrieved_contexts=query.contexts
        ),
        answer_relevancy.ascore(user_input=query.question, response=query.answer),
    )
    
    logger.info(f"[Ragas query eval] Finished eval for query id {query.id}")

    return EvalResult(
        query_id=query.id,
        faithfulness=faith_result.value,
        answer_relevancy=relevancy_result.value,
        context_utilization=context_prec_result.value,
    )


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

    settings = get_settings()
    
    if settings.eval_llm is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if evaluator LLM settings are missing"
        )
    if settings.eval_embedding is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if evaluator embedding model settings are missing"
        )

    llm = get_evaluator_llm(settings.eval_llm)
    embeddings = get_evaluator_embedding(settings.eval_embedding)

    faithfulness = Faithfulness(llm=llm)
    answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
    context_utilization = ContextUtilization(llm=llm)
    
    # voir docstring
    # il n'y aura jamis plus que max_concurrency éval.s concurrentes
    semaphore = asyncio.Semaphore(max_concurrency)
    
    async def _bounded_concurrent_eval(query: QueryRecord) -> EvalResult:
        async with semaphore:
            res = await evaluate_query(
                query,
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                context_utilization=context_utilization,
            )
            # 4s de délai entre chaque de départ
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
