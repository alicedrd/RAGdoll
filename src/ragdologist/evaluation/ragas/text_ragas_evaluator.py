import asyncio
import logging

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextUtilization,
    Faithfulness,
)

from ragdologist.evaluation.models.text_query_eval_result import TextQueryEvalResult

logger = logging.getLogger(__name__)


class TextRagasEvaluator:
    def __init__(self, eval_llm, eval_embeddings):
        # faithfulness : tout ce que le LLM a écrit dans sa réponse provient bien des extraits ?
        self.faithfulness = Faithfulness(llm=eval_llm)
        # answer relevancy : la réponse répond-elle directement
        # et complètement à la question posée ?
        self.answer_relevancy = AnswerRelevancy(
            llm=eval_llm,
            embeddings=eval_embeddings,
        )
        # context utilization : parmi tous les extraits récupérés par le retriever,
        # lesquels ont vraiment servi à produire la réponse, et étaient-ils bien placés en tête ?
        self.context_utilization = ContextUtilization(llm=eval_llm)

    async def evaluate_text_query(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> TextQueryEvalResult:
        """
        Évalue une réponse textuelle (sur docs ou sur logs) et renvoie un RagasEvalResult.
        """
        logger.info(f"[TextRagasEvaluator] Sending eval requests for query: {question}")

        faith_result, context_prec_result, relevancy_result = await asyncio.gather(
            self.faithfulness.ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ),
            self.context_utilization.ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ),
            self.answer_relevancy.ascore(
                user_input=question,
                response=answer,
            ),
        )

        logger.info("[TextRagasEvaluator] Finished eval for query")

        return TextQueryEvalResult(
            faithfulness=faith_result.value,
            answer_relevancy=relevancy_result.value,
            context_utilization=context_prec_result.value,
        )
