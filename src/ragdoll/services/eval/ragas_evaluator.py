import asyncio
import logging

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextUtilization,
    Faithfulness,
)

from ragdoll.core.config import get_settings
from ragdoll.core.exceptions import MissingSettingsError
from ragdoll.services.eval.evaluator_embedding import get_evaluator_embedding
from ragdoll.services.eval.evaluator_llm import get_evaluator_llm
from ragdoll.models.eval.eval_result import EvalResult
from ragdoll.models.registry.query_record import QueryRecord

logger = logging.getLogger(__name__)

class RagasEvaluator:
    
    
    def __init__(self):
        settings = get_settings()
    
        if settings.eval_llm is None:
            raise MissingSettingsError(
                "cannot run Ragas evaluation if evaluator LLM settings are missing"
            )
        if settings.eval_embedding is None:
            raise MissingSettingsError(
                "cannot run Ragas evaluation if evaluator embedding model settings are missing"
            )

        self.eval_llm = get_evaluator_llm(settings.eval_llm)
        self.eval_embeddings = get_evaluator_embedding(settings.eval_embedding)

        # faithfulness : tout ce que le LLM a écrit dans sa réponse provient bien des extraits ?
        self.faithfulness = Faithfulness(llm=self.eval_llm)
        # answer relevancy : la réponse répond-elle directement 
        # et complètement à la question posée ?
        self.answer_relevancy = AnswerRelevancy(llm=self.eval_llm, embeddings=self.eval_embeddings)
        # context utilization : parmi tous les extraits récup par le retriever, 
        # lesquels ont vraiment servi à produire la réponse, et est-ce qu'ils étaient
        # bien placés en tête de classement ?
        self.context_utilization = ContextUtilization(llm=self.eval_llm)
    

    async def evaluate_query(
        self,
        # represents a query record
        question: str,
        answer: str,
        contexts: list[str],
        # only for the golden dataset evals:
        # the answer the llm is supposed to give
        ground_truth: str | None = None
    ) -> EvalResult:
        """
        Evalue une trace et renvoie un objet EvalResult contenant le résultat des métriques.
        """
        logger.info(f"[Ragas query eval] Sending eval requests for query {question}")
        
        faith_result, context_prec_result, relevancy_result = await asyncio.gather(
            self.faithfulness.ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ),
            self.context_utilization.ascore(
                user_input=question, 
                response=answer,
                retrieved_contexts=contexts
            ),
            self.answer_relevancy.ascore(user_input=question, response=answer),
        )
        
        logger.info("[Ragas query eval] Finished eval for query")

        return EvalResult(
            faithfulness=faith_result.value,
            answer_relevancy=relevancy_result.value,
            context_utilization=context_prec_result.value,
        )
