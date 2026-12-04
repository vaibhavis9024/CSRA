"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    app_name: str = "CSRA"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    # Cloudflare Workers AI
    cloudflare_api_key: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_account_id: str | None = None
    cloudflare_base_url: str | None = None

    # Application LLM Defaults (Two-Tier Routing via Cloudflare Workers AI)
    llm_provider: str = "cloudflare"
    llm_model_name: str = "@cf/mistralai/mistral-small-3.1-24b-instruct"
    llm_reasoning_model_name: str = "@cf/google/gemma-4-26b-a4b-it"

    # Stage 2 Policy RAG (Qdrant + Local Embeddings)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "csra_policies"
    embedding_model_name: str = "all-MiniLM-L6-v2"
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 80
    rag_top_k: int = 4
    rag_min_score: float = 0.25

    # LangSmith Observability & Evaluation Tracing (optional)
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "csra-stage3-evals"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Stage 5 Persistence & Reliability
    sqlite_db_path: str = "data/csra_state.db"
    approval_ttl_hours: int = 24
    rag_retry_attempts: int = 1


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
