"""Shared fixtures for inframetrics tests.

Provides synthetic infrastructure metric data that simulates
real-world scenarios: SNMP counter wraps, gaps from collection
failures, outliers from sensor glitches, and daily traffic patterns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def counter_with_wraps_32() -> pd.Series:
    """Simulate SNMP ifInOctets (32-bit) wrapping at 2^32.

    Creates a counter that increments by ~10M per sample (simulating
    ~80 Mbps on a 1-minute polling interval), wrapping around 2^32.
    """
    n = 500
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    max_32 = 2**32
    increment = 10_000_000  # ~80 Mbps at 1-min intervals

    values = np.zeros(n, dtype=np.float64)
    raw_counter = 0
    for i in range(n):
        values[i] = raw_counter % max_32
        raw_counter += increment + np.random.randint(-100_000, 100_000)

    return pd.Series(values, index=index, name="ifInOctets")


@pytest.fixture
def counter_with_wraps_64() -> pd.Series:
    """Simulate a 64-bit counter that wraps (unlikely in practice,
    but tests the logic at 64-bit boundary).
    """
    max_64 = 2**64
    n = 100
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    increment = max_64 // 80  # Wraps roughly every 80 samples

    values = np.zeros(n, dtype=np.float64)
    raw_counter = max_64 - 10 * increment  # Start near the top
    for i in range(n):
        values[i] = float(raw_counter % max_64)
        raw_counter += increment

    return pd.Series(values, index=index, name="ifHCInOctets")


@pytest.fixture
def counter_with_reset() -> pd.Series:
    """Simulate a counter that resets to 0 (device reboot)."""
    n = 200
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    increment = 5_000_000

    values = np.zeros(n, dtype=np.float64)
    raw = 1_000_000_000
    for i in range(n):
        if i == 100:
            raw = 0  # Reset at sample 100
        values[i] = raw
        raw += increment

    return pd.Series(values, index=index, name="ifInOctets_reset")


@pytest.fixture
def gauge_with_gaps() -> pd.Series:
    """Simulate CPU utilization with gaps from collection failures.

    Normal CPU is 20-60%, with NaN gaps inserted at specific ranges
    to simulate missing data.
    """
    n = 300
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    np.random.seed(42)
    values = 40.0 + 15.0 * np.sin(np.linspace(0, 4 * np.pi, n)) + np.random.normal(0, 3, n)
    values = np.clip(values, 0, 100)

    series = pd.Series(values, index=index, name="cpu_util")

    # Insert gaps
    series.iloc[50:55] = np.nan   # 5-point gap
    series.iloc[150:160] = np.nan  # 10-point gap
    series.iloc[250:252] = np.nan  # 2-point gap

    return series


@pytest.fixture
def gauge_with_outliers() -> pd.Series:
    """Simulate CPU utilization with outlier spikes."""
    n = 200
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    np.random.seed(123)
    values = 45.0 + np.random.normal(0, 5, n)

    # Insert outliers
    values[20] = 500.0   # Impossible CPU value
    values[80] = -50.0   # Negative CPU value
    values[150] = 300.0  # Another spike

    return pd.Series(values, index=index, name="cpu_util_outliers")


@pytest.fixture
def seasonal_daily_data() -> pd.Series:
    """Simulate network traffic with daily seasonality.

    Traffic follows a sinusoidal daily pattern: peak during business
    hours, trough at night.
    """
    n = 1440 * 3  # 3 days at 1-min intervals
    index = pd.date_range("2026-01-01", periods=n, freq="1min")
    np.random.seed(99)

    # Daily pattern: peak at 14:00, trough at 04:00
    hours = np.arange(n) / 60.0
    daily_pattern = 100 + 50 * np.sin(2 * np.pi * (hours - 6) / 24)

    # Slight upward trend
    trend = np.linspace(0, 20, n)

    # Noise
    noise = np.random.normal(0, 5, n)

    values = daily_pattern + trend + noise
    values = np.clip(values, 0, None)

    return pd.Series(values, index=index, name="traffic_mbps")


@pytest.fixture
def simple_counter() -> pd.Series:
    """Simple monotonic counter for basic tests."""
    index = pd.date_range("2026-01-01", periods=10, freq="1min")
    values = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    return pd.Series(values, index=index, name="simple_counter", dtype=float)


@pytest.fixture
def simple_gauge() -> pd.Series:
    """Simple gauge series for basic tests."""
    index = pd.date_range("2026-01-01", periods=10, freq="1min")
    values = [50.0, 52.0, 48.0, 55.0, 51.0, 49.0, 53.0, 47.0, 54.0, 50.0]
    return pd.Series(values, index=index, name="simple_gauge")


@pytest.fixture
def multi_series() -> list[pd.Series]:
    """Multiple time series with slightly different timestamps for alignment tests."""
    idx1 = pd.date_range("2026-01-01", periods=10, freq="1min")
    idx2 = pd.date_range("2026-01-01 00:00:30", periods=10, freq="1min")  # 30s offset
    idx3 = pd.date_range("2026-01-01", periods=8, freq="1min")  # shorter

    s1 = pd.Series(range(10), index=idx1, name="cpu", dtype=float)
    s2 = pd.Series(range(100, 110), index=idx2, name="memory", dtype=float)
    s3 = pd.Series(range(200, 208), index=idx3, name="disk", dtype=float)

    return [s1, s2, s3]
