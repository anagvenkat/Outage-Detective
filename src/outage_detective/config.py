from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OUTAGE_", env_file=".env", extra="ignore")

    cache_dir: Path = Path(".cache")
    data_dir: Path = Path("data")
    corpus: str = "postmortems"
    embedder: str = "minilm-l6"
    # off because neither re-ranker beat hybrid search, see results/test.md
    reranker: str = "none"
    # documents passed to the re-ranker
    candidates: int = 30
    llm_model: str = "claude-opus-5-6"

    @property
    def index_path(self) -> Path:
        return self.cache_dir / f"{self.corpus}-{self.embedder}.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
