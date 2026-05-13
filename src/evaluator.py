from typing import Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from config import config


class EvalResult(BaseModel):
    answer_relevance: float = Field(ge=0.0, le=1.0)
    groundedness: float = Field(ge=0.0, le=1.0)
    context_utilization: float = Field(ge=0.0, le=1.0)
    reasoning: str
    overall: float = Field(ge=0.0, le=1.0)


EVAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Evaluate this AI-generated research answer. Return ONLY valid JSON, no extra text.

Metrics (0 to 1):
- answer_relevance: does the answer address the question?
- groundedness: are claims supported by the retrieved context?
- context_utilization: how well was the context used?
- overall: weighted average (relevance 40%, groundedness 40%, context 20%)

Return format:
{{"answer_relevance": 0.0, "groundedness": 0.0, "context_utilization": 0.0, "reasoning": "...", "overall": 0.0}}"""),
    ("human", "QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"),
])


class AnswerEvaluator:

    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=0.0,
            openai_api_key=config.OPENAI_API_KEY,
        )
        self.chain = EVAL_PROMPT | self.llm | JsonOutputParser(pydantic_object=EvalResult)

    def evaluate(self, question: str, answer: str, context: Optional[str] = None) -> EvalResult:
        try:
            result = self.chain.invoke({
                "question": question,
                "answer": answer,
                "context": context or "No context provided",
            })
            if isinstance(result, dict):
                return EvalResult(**result)
            return result
        except Exception as e:
            return EvalResult(
                answer_relevance=0.5,
                groundedness=0.5,
                context_utilization=0.5,
                reasoning=f"Evaluation failed: {str(e)}",
                overall=0.5,
            )
