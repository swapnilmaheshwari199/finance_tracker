from __future__ import annotations

from datetime import datetime
import asyncio

import httpx
import yfinance as yf

from config import AppSettings
from models import FilingItem, InsiderTrade, MacroSnapshot, NewsItem, OhlcvBar


class AlphaVantageClient:
    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    async def get_daily_ohlcv(self, symbol: str, limit: int = 120) -> list[OhlcvBar]:
        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": symbol,
            "outputsize": "full",
            "apikey": self.api_key,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        series = payload.get("Time Series (Daily)", {})
        bars: list[OhlcvBar] = []
        for day, row in series.items():
            bars.append(
                OhlcvBar(
                    timestamp=datetime.fromisoformat(day),
                    open=float(row["1. open"]),
                    high=float(row["2. high"]),
                    low=float(row["3. low"]),
                    close=float(row["4. close"]),
                    volume=float(row["6. volume"]),
                )
            )
        bars.sort(key=lambda b: b.timestamp)
        return bars[-limit:]

    async def get_insider_transactions(self, symbol: str, limit: int = 50) -> list[InsiderTrade]:
        params = {
            "function": "INSIDER_TRANSACTIONS",
            "symbol": symbol,
            "apikey": self.api_key,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        rows = payload.get("data", [])[:limit]
        trades: list[InsiderTrade] = []
        for row in rows:
            trades.append(
                InsiderTrade(
                    symbol=symbol,
                    filing_date=row.get("filing_date"),
                    transaction_date=row.get("transaction_date"),
                    insider_name=row.get("insider_name"),
                    title=row.get("insider_title"),
                    share_change=float(row["shares"]) if row.get("shares") else None,
                    transaction_type=row.get("transaction_type"),
                )
            )
        return trades


class SecEdgarClient:
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"

    def __init__(self, user_agent: str, timeout: float = 20.0) -> None:
        self.user_agent = user_agent
        self.timeout = timeout

    async def _get_json(self, url: str) -> dict:
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def resolve_cik(self, symbol: str) -> str | None:
        payload = await self._get_json(self.COMPANY_TICKERS)
        symbol_upper = symbol.upper()
        for _, row in payload.items():
            if row.get("ticker", "").upper() == symbol_upper:
                return str(row["cik_str"]).zfill(10)
        return None

    async def get_recent_filings(self, symbol: str, forms: set[str] | None = None, limit: int = 20) -> list[FilingItem]:
        cik = await self.resolve_cik(symbol)
        if not cik:
            return []

        payload = await self._get_json(self.SUBMISSIONS_URL.format(cik=cik))
        recent = payload.get("filings", {}).get("recent", {})
        form_values = recent.get("form", [])
        accession_values = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        docs = recent.get("primaryDocument", [])

        out: list[FilingItem] = []
        filter_forms = forms or {"10-Q", "10-K", "8-K"}
        for idx, form in enumerate(form_values):
            if form not in filter_forms:
                continue
            out.append(
                FilingItem(
                    accession_no=accession_values[idx],
                    form=form,
                    filing_date=filing_dates[idx],
                    report_date=report_dates[idx] if idx < len(report_dates) else None,
                    primary_document=docs[idx] if idx < len(docs) else None,
                )
            )
            if len(out) >= limit:
                break
        return out


class FredMacroClient:
    BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

    SERIES = {
        "fed_funds_rate": "FEDFUNDS",
        "gdp": "GDP",
        "cpi": "CPIAUCSL",
        "unemployment_rate": "UNRATE",
    }

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    async def _latest_value(self, series_id: str) -> float | None:
        params = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 12,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        for row in payload.get("observations", []):
            value = row.get("value")
            if value and value != ".":
                return float(value)
        return None

    async def get_macro_snapshot(self) -> MacroSnapshot:
        fed_funds, gdp, cpi, unemployment = await _gather4(
            self._latest_value(self.SERIES["fed_funds_rate"]),
            self._latest_value(self.SERIES["gdp"]),
            self._latest_value(self.SERIES["cpi"]),
            self._latest_value(self.SERIES["unemployment_rate"]),
        )
        return MacroSnapshot(
            fed_funds_rate=fed_funds,
            gdp=gdp,
            cpi=cpi,
            unemployment_rate=unemployment,
        )


class NewsIntelClient:
    NEWS_API_URL = "https://newsapi.org/v2/everything"

    def __init__(self, news_api_key: str, timeout: float = 20.0) -> None:
        self.news_api_key = news_api_key
        self.timeout = timeout

    async def get_company_headlines(self, symbol_or_company: str, limit: int = 40) -> list[NewsItem]:
        params = {
            "q": (
                f"{symbol_or_company} "
                "(Reuters OR Bloomberg OR earnings OR guidance OR NSE OR BSE OR Nifty OR Sensex)"
            ),
            "sortBy": "publishedAt",
            "pageSize": min(limit, 100),
            "apiKey": self.news_api_key,
            "language": "en",
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(self.NEWS_API_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        out: list[NewsItem] = []
        for article in payload.get("articles", []):
            published = article.get("publishedAt")
            out.append(
                NewsItem(
                    source=(article.get("source") or {}).get("name", "unknown"),
                    title=article.get("title", ""),
                    url=article.get("url", ""),
                    published_at=datetime.fromisoformat(published.replace("Z", "+00:00"))
                    if published
                    else None,
                    summary=article.get("description"),
                )
            )
        return out

    async def get_reddit_mentions(self, symbol: str, limit: int = 20) -> list[NewsItem]:
        url = f"https://www.reddit.com/search.json?q={symbol}&sort=new&limit={limit}"
        headers = {"User-Agent": "stock-advisor-bot/1.0"}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            payload = resp.json()

        items: list[NewsItem] = []
        children = payload.get("data", {}).get("children", [])
        for child in children:
            data = child.get("data", {})
            items.append(
                NewsItem(
                    source="reddit",
                    title=data.get("title", ""),
                    url=f"https://reddit.com{data.get('permalink', '')}",
                    summary=data.get("selftext", "")[:280] or None,
                )
            )
        return items

    async def get_x_twitter_stub(self, symbol: str) -> list[NewsItem]:
        # X/Twitter API access requires paid credentials and explicit API terms compliance.
        return [
            NewsItem(
                source="x-twitter",
                title=f"X API placeholder for {symbol}",
                url="https://developer.x.com/en/docs/twitter-api",
                summary="Configure official X API credentials before enabling this source.",
            )
        ]


async def _gather4(a, b, c, d):
    return await asyncio.gather(a, b, c, d)


class YahooFinanceIndiaClient:
    def __init__(self, preferred_exchange: str = "NSE") -> None:
        self.preferred_exchange = preferred_exchange.upper()

    def _normalize_symbol(self, symbol: str) -> str:
        clean = symbol.strip().upper()
        if clean.endswith(".NS") or clean.endswith(".BO"):
            return clean
        if self.preferred_exchange == "BSE":
            return f"{clean}.BO"
        return f"{clean}.NS"

    async def get_daily_ohlcv(self, symbol: str, limit: int = 120) -> list[OhlcvBar]:
        yf_symbol = self._normalize_symbol(symbol)

        def _download() -> list[OhlcvBar]:
            df = yf.download(yf_symbol, period="1y", interval="1d", progress=False, auto_adjust=False)
            if df.empty:
                return []
            bars: list[OhlcvBar] = []
            for timestamp, row in df.iterrows():
                bars.append(
                    OhlcvBar(
                        timestamp=timestamp.to_pydatetime().replace(tzinfo=None),
                        open=float(row["Open"]),
                        high=float(row["High"]),
                        low=float(row["Low"]),
                        close=float(row["Close"]),
                        volume=float(row["Volume"]),
                    )
                )
            bars.sort(key=lambda b: b.timestamp)
            return bars[-limit:]

        return await asyncio.to_thread(_download)

    async def get_insider_transactions(self, symbol: str, limit: int = 50) -> list[InsiderTrade]:
        # Public insider feeds for India are fragmented; keep interface stable.
        return []


class IndiaMacroClient:
    BASE = "https://api.worldbank.org/v2/country/IN/indicator/{indicator}"

    async def _latest(self, indicator: str) -> float | None:
        params = {"format": "json", "per_page": 60}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(self.BASE.format(indicator=indicator), params=params)
            resp.raise_for_status()
            payload = resp.json()

        if not isinstance(payload, list) or len(payload) < 2:
            return None
        series = payload[1]
        for row in series:
            value = row.get("value")
            if value is not None:
                return float(value)
        return None

    async def get_macro_snapshot(self) -> MacroSnapshot:
        lending_rate, gdp, cpi, unemployment = await _gather4(
            self._latest("FR.INR.LEND"),
            self._latest("NY.GDP.MKTP.CD"),
            self._latest("FP.CPI.TOTL.ZG"),
            self._latest("SL.UEM.TOTL.ZS"),
        )
        return MacroSnapshot(
            fed_funds_rate=lending_rate,
            gdp=gdp,
            cpi=cpi,
            unemployment_rate=unemployment,
        )


class NullFilingsClient:
    async def get_recent_filings(self, symbol: str, forms: set[str] | None = None, limit: int = 20) -> list[FilingItem]:
        _ = (symbol, forms, limit)
        return []


class DataSourceFactory:
    def __init__(self, settings: AppSettings) -> None:
        if settings.market_country == "IN":
            self.alpha_vantage = YahooFinanceIndiaClient(settings.market_exchange)
            self.sec_edgar = NullFilingsClient()
            self.fred = IndiaMacroClient()
        else:
            self.alpha_vantage = AlphaVantageClient(settings.alpha_vantage_api_key)
            self.sec_edgar = SecEdgarClient(settings.sec_user_agent)
            self.fred = FredMacroClient(settings.fred_api_key)
        self.news = NewsIntelClient(settings.news_api_key)
