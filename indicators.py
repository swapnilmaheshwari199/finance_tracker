from __future__ import annotations

from models import OhlcvBar, TechnicalSnapshot


def build_technical_snapshot(symbol: str, bars: list[OhlcvBar]) -> TechnicalSnapshot:
    if not bars:
        return TechnicalSnapshot(symbol=symbol, bars=[])

    sorted_bars = sorted(bars, key=lambda b: b.timestamp)
    closes = [b.close for b in sorted_bars]

    sma_20 = _sma(closes, 20)
    sma_50 = _sma(closes, 50)
    rsi_14 = _rsi(closes, 14)

    ema_12_series = _ema_series(closes, 12)
    ema_26_series = _ema_series(closes, 26)
    macd_series = [a - b for a, b in zip(ema_12_series, ema_26_series)]
    macd_signal_series = _ema_series(macd_series, 9)
    macd_hist_series = [a - b for a, b in zip(macd_series, macd_signal_series)]

    bb_mid, bb_upper, bb_lower = _bollinger(closes, 20, 2.0)

    return TechnicalSnapshot(
        symbol=symbol,
        bars=sorted_bars,
        sma_20=sma_20,
        sma_50=sma_50,
        rsi_14=rsi_14,
        macd=macd_series[-1] if macd_series else None,
        macd_signal=macd_signal_series[-1] if macd_signal_series else None,
        macd_hist=macd_hist_series[-1] if macd_hist_series else None,
        bollinger_upper=bb_upper,
        bollinger_mid=bb_mid,
        bollinger_lower=bb_lower,
    )


def _sma(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    return sum(window) / period


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1)
    ema_values: list[float] = [values[0]]
    for value in values[1:]:
        ema_values.append((value - ema_values[-1]) * alpha + ema_values[-1])
    return ema_values


def _rsi(values: list[float], period: int) -> float | None:
    if len(values) <= period:
        return None
    deltas = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(delta, 0.0) for delta in deltas]
    losses = [abs(min(delta, 0.0)) for delta in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _bollinger(values: list[float], period: int, std_mult: float) -> tuple[float | None, float | None, float | None]:
    if len(values) < period:
        return None, None, None
    window = values[-period:]
    mean = sum(window) / period
    variance = sum((value - mean) ** 2 for value in window) / period
    stddev = variance ** 0.5
    upper = mean + std_mult * stddev
    lower = mean - std_mult * stddev
    return mean, upper, lower
