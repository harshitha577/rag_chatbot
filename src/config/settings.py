"""Central configuration — all env-backed, all in one place."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    whisper_model: str = "whisper-1"

    # Paths
    data_source_dir: Path = Path("data_source")
    vector_db_dir: Path = Path("vector_db")
    app_db_path: Path = Path("vector_db/app.sqlite")
    checkpoint_db_path: Path = Path("vector_db/checkpoints.sqlite")

    # Retrieval
    top_k: int = 4
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Optional LangSmith
    langsmith_api_key: str = ""
    langsmith_project: str = "rag-chatbot"

    def model_post_init(self, __context) -> None:
        if self.langsmith_api_key:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_API_KEY"] = self.langsmith_api_key
            os.environ["LANGCHAIN_PROJECT"] = self.langsmith_project


settings = Settings()
