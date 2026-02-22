"""Tests for counter unwrap transform."""

from __future__ import annotations

import pandas as pd
import pytest

from inframetrics.transforms.counter import COUNTER_32_MAX, CounterUnwrap


class TestCounterUnwrap:
    """Tests for CounterUnwrap.transform()."""

    def test_no_wrap_passthrough(self, simple_counter: pd.Series) -> None:
        """Monotonically increasing counter should pass through unchanged."""
        unwrapper = CounterUnwrap(bits=32)
        result = unwrapper.transform(simple_counter)
        pd.testing.assert_series_equal(result, simple_counter, check_dtype=False)

    def test_32bit_single_wrap(self) -> None:
        """A single 32-bit counter wrap should be corrected."""
        index = pd.date_range("2026-01-01", periods=5, freq="1min")
        max32 = COUNTER_32_MAX
        # Values well above the reset threshold so they're treated as wraps
        values = [max32 - 200, max32 - 100, max32 // 2, max32 // 2 + 100, max32 // 2 + 200]
        series = pd.Series(values, index=index, name="test", dtype=float)

        unwrapper = CounterUnwrap(bits=32)
        result = unwrapper.transform(series)

        # After unwrap, values should be monotonically increasing
        deltas = result.diff().dropna()
        assert (deltas >= 0).all(), f"Non-monotonic after unwrap: {deltas.values}"

    def test_32bit_multiple_wraps(self, counter_with_wraps_32: pd.Series) -> None:
        """Multiple 32-bit wraps should all be corrected."""
        unwrapper = CounterUnwrap(bits=32)
        result = unwrapper.transform(counter_with_wraps_32)

        deltas = result.diff().dropna()
        assert (deltas >= 0).all(), "Should be monotonically increasing after unwrap"

    def test_64bit_wrap(self, counter_with_wraps_64: pd.Series) -> None:
        """64-bit counter wraps should be corrected."""
        unwrapper = CounterUnwrap(bits=64)
        result = unwrapper.transform(counter_with_wraps_64)

        deltas = result.diff().dropna()
        assert (deltas >= 0).all(), "Should be monotonically increasing after unwrap"

    def test_counter_reset(self, counter_with_reset: pd.Series) -> None:
        """Counter reset (drop to 0) should be handled."""
        unwrapper = CounterUnwrap(bits=32)
        result = unwrapper.transform(counter_with_reset)

        # The reset should cause an upward offset, not a negative delta
        deltas = result.diff().dropna()
        assert (deltas >= 0).all(), "Should handle reset without negative deltas"

    def test_auto_detect_32bit(self) -> None:
        """Auto-detection should select 32-bit for values < 2^31."""
        index = pd.date_range("2026-01-01", periods=3, freq="1min")
        values = [1_000_000, 2_000_000, 3_000_000]
        series = pd.Series(values, index=index, dtype=float)

        unwrapper = CounterUnwrap()
        bits = unwrapper._detect_bits(series)
        assert bits == 32

    def test_auto_detect_64bit(self) -> None:
        """Auto-detection should select 64-bit for large values."""
        index = pd.date_range("2026-01-01", periods=3, freq="1min")
        values = [COUNTER_32_MAX * 0.6, COUNTER_32_MAX * 0.7, COUNTER_32_MAX * 0.8]
        series = pd.Series(values, index=index, dtype=float)

        unwrapper = CounterUnwrap()
        bits = unwrapper._detect_bits(series)
        assert bits == 64

    def test_invalid_bits_raises(self) -> None:
        """Invalid bit width should raise ValueError."""
        with pytest.raises(ValueError, match="bits must be 32 or 64"):
            CounterUnwrap(bits=16)

    def test_empty_series(self) -> None:
        """Empty series should return empty."""
        series = pd.Series(dtype=float)
        result = CounterUnwrap().transform(series)
        assert len(result) == 0

    def test_to_deltas(self, simple_counter: pd.Series) -> None:
        """to_deltas should return per-interval increments."""
        unwrapper = CounterUnwrap(bits=32)
        deltas = unwrapper.to_deltas(simple_counter)

        assert deltas.iloc[0] == 0.0
        assert all(deltas.iloc[1:] == 100.0)

    def test_to_deltas_with_wrap(self) -> None:
        """to_deltas should produce correct deltas across wraps.

        When the post-wrap value is well above the reset threshold,
        the unwrapper treats it as a wrap (adding counter_max), not a reset.
        """
        index = pd.date_range("2026-01-01", periods=4, freq="1min")
        max32 = COUNTER_32_MAX
        # Use values well above reset threshold so they're treated as wraps
        high_post_wrap = max32 // 2  # 50% of max -- clearly not a reset
        values = [max32 - 100, max32 - 50, high_post_wrap, high_post_wrap + 100]
        series = pd.Series(values, index=index, dtype=float)

        unwrapper = CounterUnwrap(bits=32)
        deltas = unwrapper.to_deltas(series)

        assert deltas.iloc[0] == 0.0
        assert deltas.iloc[1] == 50.0  # normal increment
        # Wrap: counter_max + high_post_wrap - (max32 - 50)
        expected_wrap_delta = max32 + high_post_wrap - (max32 - 50)
        assert deltas.iloc[2] == pytest.approx(expected_wrap_delta, abs=1)
        assert deltas.iloc[3] == 100.0  # normal increment

    def test_reset_near_zero(self) -> None:
        """Values near zero after a decrease should be treated as resets."""
        index = pd.date_range("2026-01-01", periods=4, freq="1min")
        values = [1_000_000_000.0, 2_000_000_000.0, 0.0, 5_000_000.0]
        series = pd.Series(values, index=index, dtype=float)

        unwrapper = CounterUnwrap(bits=32)
        result = unwrapper.transform(series)

        # After reset handling, should still be monotonically increasing
        deltas = result.diff().dropna()
        assert (deltas >= 0).all()
