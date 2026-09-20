"""Loads config.yaml and .env into a single settings object."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    raw: dict

    @property
    def llm_provider(self) -> str:
        return self.raw["llm"]["provider"]

    @property
    def llm_model(self) -> str:
        return self.raw["llm"]["model"]

    @property
    def embedding_model(self) -> str:
        return self.raw["llm"]["embedding_model"]

    @property
    def llm_temperature(self) -> float:
        return self.raw["llm"]["temperature"]

    @property
    def knowledge_base_dir(self) -> Path:
        return PROJECT_ROOT / self.raw["rag"]["knowledge_base_dir"]

    @property
    def faiss_index_dir(self) -> Path:
        return PROJECT_ROOT / self.raw["rag"]["index_dir"]

    @property
    def chunk_size(self) -> int:
        return self.raw["rag"]["chunk_size"]

    @property
    def chunk_overlap(self) -> int:
        return self.raw["rag"]["chunk_overlap"]

    @property
    def rag_top_k(self) -> int:
        return self.raw["rag"]["top_k"]

    @property
    def market_cache_ttl(self) -> int:
        return self.raw["market_data"]["cache_ttl_seconds"]

    @property
    def default_history_period(self) -> str:
        return self.raw["market_data"]["default_history_period"]

    @property
    def news_limit(self) -> int:
        return self.raw["market_data"]["news_limit"]

    @property
    def expected_returns(self) -> dict:
        return self.raw["goal_planning"]["expected_annual_return"]

    @property
    def app_title(self) -> str:
        return self.raw["app"]["title"]

    @property
    def disclaimer(self) -> str:
        return self.raw["app"]["disclaimer"].strip()

    @property
    def google_api_key(self) -> str | None:
        return os.environ.get("GOOGLE_API_KEY")


@lru_cache
def get_settings(config_path: str | Path | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Settings(raw=raw)
