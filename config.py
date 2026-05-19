from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class AzureOpenAISettings:
    endpoint: str
    api_key: str
    api_version: str
    model_deployment: str
    embedding_model: str | None = None

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "AzureOpenAISettings":
        if env_file:
            load_dotenv(env_file)
        else:
            # Reuse the same env contract used by dev/.env when present.
            dev_env = Path(__file__).resolve().parents[1] / "dev" / ".env"
            if dev_env.exists():
                load_dotenv(dev_env)
            else:
                load_dotenv()

        endpoint = os.getenv("AZ_OPENAI_ENDPOINT", "").strip().rstrip("/")
        api_key = os.getenv("AZ_OPENAI_KEY", "").strip()
        api_version = os.getenv("AZ_OPENAI_VERSION", "").strip()
        model_deployment = os.getenv("AZ_MODEL_DEPLOYMENT_NAME", "").strip()
        embedding_model = os.getenv("AZ_OPENAI_EMBEDDING_MODEL")

        missing: list[str] = []
        if not endpoint:
            missing.append("AZ_OPENAI_ENDPOINT")
        if not api_key:
            missing.append("AZ_OPENAI_KEY")
        if not api_version:
            missing.append("AZ_OPENAI_VERSION")
        if not model_deployment:
            missing.append("AZ_MODEL_DEPLOYMENT_NAME")

        if missing:
            raise ValueError(
                "Missing required environment variables: " + ", ".join(missing)
            )

        return cls(
            endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            model_deployment=model_deployment,
            embedding_model=embedding_model,
        )


@dataclass(frozen=True)
class AppSettings:
    market_country: str
    market_exchange: str
    alpha_vantage_api_key: str
    fred_api_key: str
    news_api_key: str
    sec_user_agent: str
    redis_url: str
    supabase_url: str
    supabase_service_key: str

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "AppSettings":
        if env_file:
            load_dotenv(env_file)
        else:
            dev_env = Path(__file__).resolve().parents[1] / "dev" / ".env"
            if dev_env.exists():
                load_dotenv(dev_env)
            else:
                load_dotenv()

        return cls(
            market_country=os.getenv("MARKET_COUNTRY", "IN").strip().upper(),
            market_exchange=os.getenv("MARKET_EXCHANGE", "NSE").strip().upper(),
            alpha_vantage_api_key=os.getenv("ALPHA_VANTAGE_API_KEY", "").strip(),
            fred_api_key=os.getenv("FRED_API_KEY", "").strip(),
            news_api_key=os.getenv("NEWS_API_KEY", "").strip(),
            sec_user_agent=os.getenv(
                "SEC_USER_AGENT",
                "stock-advisor-bot/1.0 (contact: your-email@example.com)",
            ).strip(),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0").strip(),
            supabase_url=os.getenv("SUPABASE_URL", "").strip(),
            supabase_service_key=os.getenv("SUPABASE_SERVICE_KEY", "").strip(),
        )
