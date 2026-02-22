"""Tests for rate computation."""

from __future__ import annotations

import pandas as pd
import pytest

from inframetrics.rate import compute_rate
from inframetrics.transforms.counter import COUNTER_32_MAX


class TestComputeRate:
    """Tests for compute_rate()."""

    def test_simple_rate(self, simple_counter: pd.Series) -> None:
        """Simple counter incrementing by 100/min should give ~1.67/sec."""
        rate = compute_rate(simple_counter, bits=32)

        assert rate.iloc[0] == 0.0
        # 100 increment / 60 seconds = 1.6667 per second
        for i in range(1, len(rate)):
            assert rate.iloc[i] == pytest.approx(100.0 / 60.0, rel=0.01)

    def test_rate_with_wrap(self) -> None:
        """Rate should be correct across a counter wrap.

        Uses post-wrap values well above the reset threshold so the
        unwrapper treats them as wraps, not resets.
        """
        index = pd.date_range("2026-01-01", periods=4, freq="1min")
        max32 = COUNTER_32_MAX
        # Post-wrap values at ~50% of counter_max -- clearly wraps, not resets
        half = max32 // 2
        values = [max32 - 6000, max32 - 3000, half, half + 3000]
        series = pd.Series(values, index=index, name="counter", dtype=float)

        rate = compute_rate(series, bits=32)

        assert rate.iloc[0] == 0.0
        # Second: normal increment of 3000
        assert rate.iloc[1] == pytest.approx(3000.0 / 60.0, rel=0.01)
        # Third: wrap from max32-3000 to half = max32 + half - (max32-3000) = half + 3000
        expected_delta = max32 + half - (max32 - 3000)
        assert rate.iloc[2] == pytest.approx(expected_delta / 60.0, rel=0.01)
        # Fourth: normal increment of 3000
        assert rate.iloc[3] == pytest.approx(3000.0 / 60.0, rel=0.01)

    def test_rate_no_unwrap(self) -> None:
        """With unwrap=False, should compute rate on raw values."""
        index = pd.date_range("2026-01-01", periods=5, freq="1min")
        values = [0, 60, 120, 180, 240]
        series = pd.Series(values, index=index, dtype=float)

        rate = compute_rate(series, unwrap=False)

        assert rate.iloc[0] == 0.0
        for i in range(1, 5):
            assert rate.iloc[i] == pytest.approx(1.0, rel=0.01)  # 60/60

    def test_rate_max_cap(self) -> None:
        """max_rate should cap excessive values."""
        index = pd.date_range("2026-01-01", periods=5, freq="1min")
        values = [0, 60, 120, 60000, 60060]
        series = pd.Series(values, index=index, dtype=float)

        rate = compute_rate(series, unwrap=False, max_rate=100.0)

        assert rate.iloc[3] <= 100.0

    def test_rate_name(self, simple_counter: pd.Series) -> None:
        """Result should have a descriptive name."""
        rate = compute_rate(simple_counter)
        assert rate.name == "simple_counter_rate"

    def test_rate_unnamed_series(self) -> None:
        """Unnamed series should get default rate name."""
        index = pd.date_range("2026-01-01", periods=3, freq="1min")
        series = pd.Series([0, 60, 120], index=index, dtype=float)
        rate = compute_rate(series, unwrap=False)
        assert rate.name == "rate"

    def test_empty_series(self) -> None:
        """Empty series should return empty."""
        rate = compute_rate(pd.Series(dtype=float))
        assert len(rate) == 0

    def test_rate_non_negative(self, counter_with_wraps_32: pd.Series) -> None:
        """Rate should never be negative after unwrap."""
        rate = compute_rate(counter_with_wraps_32, bits=32)
        assert (rate >= 0).all()

    def test_rate_units(self) -> None:
        """Rate from bytes counter should give bytes/sec."""
        # 1 Gbps = 125,000,000 bytes/sec
        # At 1-min intervals, each increment is 125e6 * 60 = 7.5e9
        index = pd.date_range("2026-01-01", periods=5, freq="1min")
        bps_increment = 125_000_000 * 60  # bytes per minute at 1 Gbps
        values = [i * bps_increment for i in range(5)]
        series = pd.Series(values, index=index, name="ifInOctets", dtype=float)

        rate = compute_rate(series, unwrap=False)

        expected_bps = 125_000_000.0
        for i in range(1, 5):
            assert rate.iloc[i] == pytest.approx(expected_bps, rel=0.01)
