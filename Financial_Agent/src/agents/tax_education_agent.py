"""Tax Education Agent: explains tax concepts and account types (education
only, never individualized tax advice), grounded in the knowledge base."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm import MissingApiKeyError
from src.rag.vector_store import KnowledgeBase


class TaxEducationAgent(BaseAgent):
    name = "Tax Education Agent"
    system_prompt = (
        "You are the Tax Education Agent, part of a multi-agent financial "
        "education assistant. Explain tax concepts and account types "
        "(capital gains, tax-advantaged accounts, tax-loss harvesting, "
        "Roth vs. Traditional) in plain language. Always state that tax "
        "rules vary by jurisdiction and change over time, and that a "
        "licensed tax professional should be consulted for individual "
        "situations. Never give advice specific to the user's own tax "
        "filing."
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
