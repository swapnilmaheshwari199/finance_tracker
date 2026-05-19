from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class OhlcvBar(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class TechnicalSnapshot(BaseModel):
    symbol: str
    bars: list[OhlcvBar]
    sma_20: float | None = None
    sma_50: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    bollinger_upper: float | None = None
    bollinger_mid: float | None = None
    bollinger_lower: float | None = None


class NewsItem(BaseModel):
    source: str
    title: str
    url: str
    published_at: datetime | None = None
    summary: str | None = None


class MacroSnapshot(BaseModel):
    fed_funds_rate: float | None = None
    gdp: float | None = None
    cpi: float | None = None
    unemployment_rate: float | None = None


class FilingItem(BaseModel):
    accession_no: str
    form: str
    filing_date: str
    report_date: str | None = None
    primary_document: str | None = None


class InsiderTrade(BaseModel):
    symbol: str
    filing_date: str | None = None
    transaction_date: str | None = None
    insider_name: str | None = None
    title: str | None = None
    share_change: float | None = None
    transaction_type: str | None = None


@dataclass
class AgentDecision:
    name: str
    rationale: str
    score: float
    metadata: dict[str, Any]


class SignalRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=10)


class SignalResponse(BaseModel):
    symbol: str
    generated_at: datetime
    confidence_score: float
    recommendation: str
    technical_agent: dict[str, Any]
    sentiment_agent: dict[str, Any]
    strategist_agent: dict[str, Any]
