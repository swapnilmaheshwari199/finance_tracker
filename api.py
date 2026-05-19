from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import AsyncIterator
import json

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from agentic_engine import AgenticStockAdvisor
from az_openai_client import build_azure_openai_client
from config import AppSettings
from data_sources import DataSourceFactory
from models import SignalRequest, SignalResponse

app = FastAPI(title="Agentic Stock Advisor", version="0.1.0")

_latest_signals: dict[str, SignalResponse] = {}
_watchlist: set[str] = set()
_subscribers: set[asyncio.Queue[str]] = set()


async def _broadcast(signal: SignalResponse) -> None:
    payload = signal.model_dump_json()
    stale: list[asyncio.Queue[str]] = []
    for queue in _subscribers:
        try:
            queue.put_nowait(payload)
        except Exception:
            stale.append(queue)
    for queue in stale:
        _subscribers.discard(queue)


async def _watchlist_worker(advisor: AgenticStockAdvisor) -> None:
    while True:
        if _watchlist:
            for symbol in list(_watchlist):
                try:
                    signal = await advisor.generate_signal(symbol)
                    _latest_signals[symbol] = signal
                    await _broadcast(signal)
                except Exception:
                    # Keep worker resilient; production code should emit metrics/logs.
                    pass
        await asyncio.sleep(30)


@app.on_event("startup")
async def startup() -> None:
    app_settings = AppSettings.from_env()
    client, az_settings = build_azure_openai_client()
    sources = DataSourceFactory(app_settings)
    advisor = AgenticStockAdvisor(
        client=client,
        model_deployment=az_settings.model_deployment,
        sources=sources,
    )
    app.state.advisor = advisor
    app.state.worker_task = asyncio.create_task(_watchlist_worker(advisor))


@app.on_event("shutdown")
async def shutdown() -> None:
    task: asyncio.Task | None = getattr(app.state, "worker_task", None)
    if task and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "watchlist_size": len(_watchlist)}


@app.post("/watchlist/{symbol}")
async def add_watch_symbol(symbol: str) -> dict:
    _watchlist.add(symbol.upper())
    return {"status": "added", "symbol": symbol.upper()}


@app.post("/signals/generate", response_model=SignalResponse)
async def generate_signal(payload: SignalRequest) -> SignalResponse:
    advisor: AgenticStockAdvisor = app.state.advisor
    try:
        signal = await advisor.generate_signal(payload.symbol.upper())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _latest_signals[payload.symbol.upper()] = signal
    await _broadcast(signal)
    return signal


@app.get("/signals/latest/{symbol}", response_model=SignalResponse)
async def latest_signal(symbol: str) -> SignalResponse:
    key = symbol.upper()
    if key not in _latest_signals:
        raise HTTPException(status_code=404, detail=f"No signal found for {key}")
    return _latest_signals[key]


@app.websocket("/ws/signals")
async def ws_signals(websocket: WebSocket) -> None:
    await websocket.accept()
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
    _subscribers.add(queue)
    try:
        while True:
            message = await queue.get()
            await websocket.send_text(message)
    except WebSocketDisconnect:
        pass
    finally:
        _subscribers.discard(queue)


async def _sse_events() -> AsyncIterator[str]:
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
    _subscribers.add(queue)
    try:
        while True:
            msg = await queue.get()
            yield f"data: {msg}\n\n"
    finally:
        _subscribers.discard(queue)


@app.get("/sse/signals")
async def sse_signals() -> StreamingResponse:
    return StreamingResponse(_sse_events(), media_type="text/event-stream")
