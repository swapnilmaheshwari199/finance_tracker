# Automated AI Stock Advisor - Production System Design

## 1. Data Engineering and Ingestion

### Hot/Cold Strategy

- Hot store (Redis):
  - Keep last 50 ticks per symbol in `ticks:{symbol}` list.
  - Fast low-latency reads for UI and signal workers.
  - TTL recommended for intraday noise cleanup.
- Cold store (Supabase Postgres):
  - Persist normalized OHLCV bars and signal logs.
  - Store embeddings in `pgvector` for semantic retrieval.
  - Maintain immutable event history for audits.

### WebSocket Listener Reliability

- Reconnect strategy:
  - Exponential backoff with jitter, capped retry delay.
  - Retry forever for market stream continuity.
- Heartbeat:
  - Send ping every 10s, expect pong under 3 intervals.
  - Force reconnect on stale heartbeat.
- Data consistency:
  - Sequence guard (`last_seq`) to detect gaps.
  - On gaps, trigger REST backfill for missing candles.

### Core WebSocket Listener Snippet (Python)

```python
import asyncio
import json
import random
import websockets


async def stream_ohlcv(ws_url: str, on_tick):
    retry = 1.0
    while True:
        try:
            async with websockets.connect(ws_url, ping_interval=10, ping_timeout=30) as ws:
                retry = 1.0
                last_seq = None
                async for raw in ws:
                    msg = json.loads(raw)
                    seq = msg.get("seq")
                    if last_seq is not None and seq is not None and seq != last_seq + 1:
                        await on_tick({"type": "gap_detected", "from": last_seq, "to": seq})
                    last_seq = seq if seq is not None else last_seq
                    await on_tick(msg)
        except Exception:
            await asyncio.sleep(retry + random.random())
            retry = min(retry * 2, 30)
```

## 2. Vector-RAG Pipeline

### Chunking Strategy

- Input examples:
  - 50-page 10-Q filing.
  - 100+ news/social headlines.
- Use `RecursiveCharacterTextSplitter`:
  - `chunk_size=1200`
  - `chunk_overlap=150`
- Metadata tags:
  - `symbol`, `source`, `published_at`, `filing_type`, `section`.

### Embedding Model Choice and Apple Silicon

- Model: `nomic-embed-text` via Ollama for local embeddings.
- Apple Silicon notes:
  - Run Ollama natively on macOS.
  - Use Metal backend automatically (MPS path in dependent ML stacks).
  - Batch embeddings in 32-128 chunk windows to balance latency and memory.

### Supabase Vector Search Snippet (Python)

```python
import asyncpg


async def vector_search(dsn: str, embedding: str, symbol: str, top_k: int = 5):
    query = """
    SELECT id, headline, source, 1 - (embedding <=> $1::vector) AS similarity
    FROM news_embeddings
    WHERE symbol = $2
    ORDER BY embedding <=> $1::vector
    LIMIT $3;
    """
    conn = await asyncpg.connect(dsn)
    try:
        return await conn.fetch(query, embedding, symbol, top_k)
    finally:
        await conn.close()
```

## 3. Multi-Agent Reasoning Flow

### Agent A - Technical Analyst

- Inputs:
  - Latest OHLCV bars and computed indicators.
- Outputs:
  - Trend/momentum narrative.
  - Quant score based on RSI, MACD, Bollinger, MA alignment.

### Agent B - Sentiment Analyst

- Inputs:
  - Vector-RAG retrieval over filings, headlines, social mentions.
  - Insider transactions and event tags.
- Outputs:
  - Sentiment/risk score.
  - Key bullish/bearish drivers with source citations.

### Agent C - Strategist

- Inputs:
  - Agent A and Agent B outputs.
  - Macro context (rates, GDP, CPI, unemployment).
- Outputs:
  - `confidence_score` in $[0,100]$.
  - Recommendation: `BUY` / `HOLD` / `SELL`.
  - Horizon and risk notes.

### Agentic Control Rules

- Force explicit handling of:
  - Data freshness lag by source.
  - Cross-source disagreement.
  - Missing data fallback behavior.

## 4. System Communication: Backend to Frontend

### WebSockets vs SSE

- WebSockets:
  - Bidirectional.
  - Best for interactive dashboards, watchlist edits, live alerts.
  - Better when frontend also sends commands.
- SSE:
  - Simpler unidirectional stream.
  - Auto-reconnect in browsers.
  - Great for pure push updates with low client complexity.

Recommendation:
- Use WebSockets for main trading dashboard.
- Keep SSE as compatibility fallback for constrained deployments.

## 5. Database Schema (SQL)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS stocks (
  id BIGSERIAL PRIMARY KEY,
  symbol TEXT NOT NULL UNIQUE,
  company_name TEXT,
  sector TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS news_embeddings (
  id BIGSERIAL PRIMARY KEY,
  symbol TEXT NOT NULL,
  source TEXT NOT NULL,
  headline TEXT NOT NULL,
  content TEXT,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  embedding VECTOR(768) NOT NULL,
  published_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_news_embeddings_symbol ON news_embeddings(symbol);
CREATE INDEX IF NOT EXISTS idx_news_embeddings_ivfflat
  ON news_embeddings USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);

CREATE TABLE IF NOT EXISTS signals_log (
  id BIGSERIAL PRIMARY KEY,
  symbol TEXT NOT NULL,
  recommendation TEXT NOT NULL,
  confidence_score NUMERIC(5,2) NOT NULL CHECK (confidence_score >= 0 AND confidence_score <= 100),
  technical_payload JSONB NOT NULL,
  sentiment_payload JSONB NOT NULL,
  strategist_payload JSONB NOT NULL,
  model_version TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_signals_symbol_created ON signals_log(symbol, created_at DESC);
```

## 6. Security and Infrastructure

### Docker Deployment

- Backend container:
  - FastAPI app + async workers.
- Redis container:
  - Tick cache and pub/sub.
- Supabase:
  - Managed Postgres + pgvector.
- Optional local inference container:
  - Ollama with Llama 3 and embedding model.

### Secrets Handling

- Keep all API keys in environment variables.
- Do not commit `.env`.
- Rotate service keys periodically.
- Use read-only keys for data providers where possible.

## End-to-End Sequence Diagram (Mermaid)

```mermaid
sequenceDiagram
    participant WS as Market WS Feed
    participant ING as Ingestion Worker
    participant RED as Redis (Hot)
    participant DB as Supabase (Cold+Vector)
    participant AGA as Agent A (Technical)
    participant AGB as Agent B (Sentiment)
    participant AGC as Agent C (Strategist)
    participant API as FastAPI
    participant UI as React Dashboard

    WS->>ING: Tick/OHLCV stream
    ING->>RED: Push last 50 ticks
    ING->>DB: Upsert candle/event
    API->>DB: Fetch filings/news/macro context
    API->>AGA: Technical prompt + indicators
    API->>AGB: RAG retrieval + sentiment prompt
    AGA-->>API: Technical score
    AGB-->>API: Sentiment score
    API->>AGC: Fuse scores + consistency constraints
    AGC-->>API: Confidence + BUY/HOLD/SELL
    API->>DB: Insert signals_log
    API-->>UI: WebSocket/SSE signal update
```

## Ultra-Detailed Prompt for High-Reasoning Model

```text
Role: Lead Cloud Architect and Quantitative Systems Engineer.
Objective: Design a real-time, AI-driven stock analysis and guidance system. The system must monitor live market feeds, use RAG for news context, and output trade signals via a dashboard.

Hard Constraints:
1) Explicitly reason about latency budget per component (ingestion, retrieval, agent scoring, UI push).
2) Explicitly define data consistency strategy for out-of-order ticks, duplicate events, and stale macro/news snapshots.
3) Use agentic decomposition with at least three agents:
   - Agent A Technical Analyst
   - Agent B Sentiment Analyst
   - Agent C Strategist
4) Include fallback logic when one source fails.
5) Include production observability: metrics, tracing, and alert thresholds.

Core Technical Stack:
- Python 3.12+, FastAPI, asyncio workers
- WebSockets from Alpaca/Polygon for real-time OHLCV
- Redis hot cache for last 50 ticks
- Supabase Postgres + pgvector for cold history and semantic retrieval
- Multi-agent orchestration (LangGraph or CrewAI)
- Apple Silicon optimization for local embeddings and optional LLM inference (Ollama/Llama 3)
- React + Tailwind + Lucide + Recharts frontend

Output required:
A) System architecture with component boundaries
B) Hot/cold storage data model and retention policies
C) WebSocket reconnection + heartbeat pseudocode
D) Vector-RAG chunking and embedding pipeline parameters
E) Multi-agent orchestration graph and confidence score formula
F) API routes and worker logic with payload schemas
G) SQL schema for stocks, news_embeddings(vector), signals_log
H) Security model for API keys, RBAC, and deployment secrets
I) Mermaid sequence diagram
J) Risk register with top 10 failure modes and mitigations
```
