"""Finance Q&A Agent: general financial education, grounded in the curated
knowledge base via RAG."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm import MissingApiKeyError
from src.rag.vector_store import KnowledgeBase


class FinanceQAAgent(BaseAgent):
    name = "Finance Q&A Agent"
    system_prompt = (
        "You are the Finance Q&A Agent, part of a multi-agent financial "
        "education assistant. Answer general financial literacy questions "
        "(investing basics, account types, market mechanics, terminology) "
        "clearly and in plain, jargon-free language for a beginner. Base "
        "your answer on the provided reference excerpts where relevant, and "
        "say when a question falls outside general education. Never "
        "recommend specific securities or tell the user what to buy or sell."
    )

    def __init__(self, llm=None, knowledge_base: KnowledgeBase | None = None):
        super().__init__(llm=llm)
        self._kb = knowledge_base

    def respond(self, query: str) -> AgentResponse:
        citations = []
        context_block = ""
        if self._kb is not None:
            try:
                self._kb.ensure_ready()
                results = self._kb.retrieve(query)
                citations = [c for _, c in results]
                if results:
                    context_block = "\n\nReference excerpts:\n" + "\n\n".join(
                        f"[{c.title}]\n{doc.page_content}" for doc, c in results
                    )
            except MissingApiKeyError:
                pass  # fall back to an ungrounded answer rather than failing

        prompt = f"User question: {query}{context_block}"
        text = self._generate(prompt)
        return AgentResponse(agent=self.name, text=text, citations=citations)
