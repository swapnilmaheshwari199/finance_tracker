from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from typing import Any

from openai import AsyncAzureOpenAI

from data_sources import DataSourceFactory
from indicators import build_technical_snapshot
from models import AgentDecision, SignalResponse


class AgenticStockAdvisor:
    def __init__(
        self,
        client: AsyncAzureOpenAI,
        model_deployment: str,
        sources: DataSourceFactory,
    ) -> None:
        self.client = client
        self.model_deployment = model_deployment
        self.sources = sources

    async def _ask_agent(self, system_prompt: str, user_prompt: str) -> str:
        result = await self.client.chat.completions.create(
            model=self.model_deployment,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return result.choices[0].message.content or ""

    async def _collect_market_context(self, symbol: str) -> dict[str, Any]:
        async def safe(coro, fallback):
            try:
                return await coro
            except Exception:
                return fallback

        bars_task = safe(self.sources.alpha_vantage.get_daily_ohlcv(symbol), [])
        filings_task = safe(self.sources.sec_edgar.get_recent_filings(symbol), [])
        macro_task = safe(self.sources.fred.get_macro_snapshot(), None)
        news_task = safe(self.sources.news.get_company_headlines(symbol), [])
        reddit_task = safe(self.sources.news.get_reddit_mentions(symbol), [])
        x_task = safe(self.sources.news.get_x_twitter_stub(symbol), [])
        insider_task = safe(self.sources.alpha_vantage.get_insider_transactions(symbol), [])

        bars, filings, macro, news, reddit, x_posts, insider = await asyncio.gather(
            bars_task,
            filings_task,
            macro_task,
            news_task,
            reddit_task,
            x_task,
            insider_task,
        )

        technical = build_technical_snapshot(symbol, bars)

        return {
            "symbol": symbol.upper(),
            "technical": technical.model_dump(mode="json"),
            "filings": [f.model_dump(mode="json") for f in filings],
            "macro": macro.model_dump(mode="json") if macro else {},
            "news": [n.model_dump(mode="json") for n in news],
            "reddit": [r.model_dump(mode="json") for r in reddit],
            "x": [x.model_dump(mode="json") for x in x_posts],
            "insider": [i.model_dump(mode="json") for i in insider],
        }

    async def generate_signal(self, symbol: str) -> SignalResponse:
        context = await self._collect_market_context(symbol)

        technical_system = (
            "You are Agent A: Technical Analyst. "
            "Use RSI, MACD, Bollinger, and trend structure to classify trend, momentum, "
            "and risk. Return JSON with keys: rationale, score, tags."
        )
        technical_user = json.dumps(context["technical"], ensure_ascii=True)

        sentiment_system = (
            "You are Agent B: Sentiment Analyst. "
            "Use provided headlines, filings, social chatter, and insider trades. "
            "Focus on causality and recency. Return JSON with keys: rationale, score, drivers."
        )
        sentiment_user = json.dumps(
            {
                "news": context["news"],
                "reddit": context["reddit"],
                "x": context["x"],
                "filings": context["filings"],
                "insider": context["insider"],
            },
            ensure_ascii=True,
        )

        t_raw, s_raw = await asyncio.gather(
            self._ask_agent(technical_system, technical_user),
            self._ask_agent(sentiment_system, sentiment_user),
        )

        strategist_system = (
            "You are Agent C: Strategist. Combine Agent A and Agent B and macro context. "
            "You must consider latency of each source, stale-data risk, and cross-source consistency. "
            "Return STRICT JSON: "
            "{confidence_score: number 0-100, recommendation: BUY|HOLD|SELL, rationale: string, "
            "risk_notes: string, execution_horizon: string}."
        )
        strategist_user = json.dumps(
            {
                "symbol": context["symbol"],
                "agent_a": t_raw,
                "agent_b": s_raw,
                "macro": context["macro"],
            },
            ensure_ascii=True,
        )

        strategist_raw = await self._ask_agent(strategist_system, strategist_user)

        def parse_or_default(raw: str, fallback: dict[str, Any]) -> dict[str, Any]:
            try:
                return json.loads(raw)
            except Exception:
                return fallback

        tech = parse_or_default(t_raw, {"rationale": t_raw, "score": 50, "tags": []})
        senti = parse_or_default(s_raw, {"rationale": s_raw, "score": 50, "drivers": []})
        strat = parse_or_default(
            strategist_raw,
            {
                "confidence_score": 50,
                "recommendation": "HOLD",
                "rationale": strategist_raw,
                "risk_notes": "Unable to parse structured strategist response.",
                "execution_horizon": "swing",
            },
        )

        confidence_score = float(max(0.0, min(100.0, strat.get("confidence_score", 50))))

        return SignalResponse(
            symbol=context["symbol"],
            generated_at=datetime.now(timezone.utc),
            confidence_score=confidence_score,
            recommendation=str(strat.get("recommendation", "HOLD")).upper(),
            technical_agent=tech,
            sentiment_agent=senti,
            strategist_agent={
                **strat,
                "raw": strategist_raw,
                "source_consistency_check": _source_consistency_check(context),
                "latency_assessment": _latency_assessment(context),
            },
        )


def _source_consistency_check(context: dict[str, Any]) -> dict[str, Any]:
    news_count = len(context.get("news", []))
    filings_count = len(context.get("filings", []))
    insider_count = len(context.get("insider", []))
    return {
        "news_count": news_count,
        "filings_count": filings_count,
        "insider_count": insider_count,
        "status": "ok" if (news_count + filings_count + insider_count) > 0 else "sparse",
    }


def _latency_assessment(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "market_data": "near-real-time if WebSocket ingest is enabled; otherwise REST snapshot",
        "filings": "event-driven, low-frequency",
        "macro": "slow-moving monthly/quarterly",
        "news_social": f"batch count={len(context.get('news', [])) + len(context.get('reddit', []))}",
    }
