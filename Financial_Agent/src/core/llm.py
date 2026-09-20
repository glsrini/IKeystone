"""Gemini chat model and embeddings, built from Settings.

Raises a clear error at call time (not import time) if GOOGLE_API_KEY is
missing, so the rest of the app (RAG chunking, market data, math) can be
imported and tested without a key.
"""
from __future__ import annotations

from functools import lru_cache

from src.core.config import Settings, get_settings


class MissingApiKeyError(RuntimeError):
    pass


def get_chat_model(settings: Settings | None = None, temperature: float | None = None):
    settings = settings or get_settings()
    if not settings.google_api_key:
        raise MissingApiKeyError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
    )


@lru_cache
def get_embeddings(settings: Settings | None = None):
    settings = settings or get_settings()
    if not settings.google_api_key:
        raise MissingApiKeyError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
