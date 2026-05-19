from __future__ import annotations

import os

import certifi
import httpx
from agents import (
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
    set_tracing_export_api_key,
)
from openai import AsyncAzureOpenAI

from config import AzureOpenAISettings


def configure_agents_sdk_for_azure(settings: AzureOpenAISettings) -> AsyncAzureOpenAI:
    # Matches dev setup behavior for corporate/self-signed cert environments.
    http_client = httpx.AsyncClient(verify=False)  # noqa: S501
    _ = certifi.where()

    client = AsyncAzureOpenAI(
        api_key=settings.api_key,
        api_version=settings.api_version,
        azure_endpoint=settings.endpoint,
        http_client=http_client,
    )

    tracing_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if tracing_api_key:
        set_tracing_export_api_key(tracing_api_key)
        set_tracing_disabled(False)
    else:
        set_tracing_disabled(True)

    set_default_openai_client(client)
    set_default_openai_api("chat_completions")
    return client


def build_azure_openai_client(env_file: str | None = None) -> tuple[AsyncAzureOpenAI, AzureOpenAISettings]:
    settings = AzureOpenAISettings.from_env(env_file=env_file)
    client = configure_agents_sdk_for_azure(settings)
    return client, settings
