import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


class Settings:
    def __init__(self):
        self.app_name: str = "Football AI Platform"
        self.debug: bool = os.getenv("DEBUG", "true").lower() == "true"
        self.environment: str = os.getenv("ENVIRONMENT", "development")
        self.redis_host: str = os.getenv("REDIS_HOST", "localhost")
        self.redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
        self.redis_db: int = int(os.getenv("REDIS_DB", "0"))
        self.redis_ttl_seconds: int = int(os.getenv("REDIS_TTL_SECONDS", "600"))
        self.football_data_api_token: str = os.getenv("FOOTBALL_DATA_API_TOKEN", "")
        self.data_refresh_interval_minutes: int = 15
        self.model_path: str = "data/models/lr_over25.npz"
        self.model_registry_path: str = "data/models/registry.json"
        self.ollama_base_url: str = "http://localhost:11434"
        self.llm_enabled: bool = False

    @property
    def database_url(self) -> str:
        return "sqlite:///football.db"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
