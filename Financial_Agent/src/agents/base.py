"""Shared building blocks for the six specialized agents."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.core.config import get_settings
from src.core.llm import get_chat_model

DISCLAIMER = (
    "This is general financial education, not personalized financial, "
    "investment, or tax advice."
)


@dataclass
class AgentResponse:
    agent: str
    text: str
    citations: list = field(default_factory=list)
    data: dict | None = None


class BaseAgent:
    """Every agent wraps an LLM call behind a fixed system prompt. The LLM
    is injectable so agents can be unit-tested with a fake model that never
    calls a real API."""

    name: str = "base"
    system_prompt: str = "You are a helpful financial education assistant."

    def __init__(self, llm=None):
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_chat_model()
        return self._llm

    def _generate(self, user_content: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(content=f"{self.system_prompt}\n\n{DISCLAIMER}"),
            HumanMessage(content=user_content),
        ]
        result = self.llm.invoke(messages)
        return result.content if hasattr(result, "content") else str(result)
