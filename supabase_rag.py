from __future__ import annotations

import json

import asyncpg


def to_pgvector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in values) + "]"


async def vector_search_news(
    dsn: str,
    embedding: list[float],
    symbol: str,
    top_k: int = 5,
) -> list[dict]:
    query = """
    SELECT
      id,
      symbol,
      headline,
      source,
      published_at,
      metadata,
      1 - (embedding <=> $1::vector) AS similarity
    FROM news_embeddings
    WHERE symbol = $2
    ORDER BY embedding <=> $1::vector
    LIMIT $3;
    """
    conn = await asyncpg.connect(dsn)
    try:
        rows = await conn.fetch(query, to_pgvector_literal(embedding), symbol.upper(), top_k)
        return [
            {
                "id": r["id"],
                "symbol": r["symbol"],
                "headline": r["headline"],
                "source": r["source"],
                "published_at": r["published_at"].isoformat() if r["published_at"] else None,
                "similarity": float(r["similarity"]),
                "metadata": json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"],
            }
            for r in rows
        ]
    finally:
        await conn.close()
