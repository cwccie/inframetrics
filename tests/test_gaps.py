"""Tests for gap detection and filling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inframetrics.transforms.gaps import GapFiller


class TestGapDetection:
    """Tests for GapFiller.detect_gaps()."""

    def test_detect_single_gap(self, gauge_with_gaps: pd.Series) -> None:
        """Should detect gaps in the series."""
        filler = GapFiller()
        gaps = filler.detect_gaps(gauge_with_gaps)

        assert len(gaps) == 3  # Three gap regions inserted in fixture

    def test_detect_no_gaps(self, simple_gauge: pd.Series) -> None:
        """No gaps should return empty DataFrame."""
        filler = GapFiller()
        gaps = filler.detect_gaps(simple_gauge)

        assert len(gaps) == 0

    def test_detect_empty_series(self) -> None:
        """Empty series should return empty gaps."""
        filler = GapFiller()
        gaps = filler.detect_gaps(pd.Series(dtype=float))

        assert len(gaps) == 0

    def test_gap_durations(self, gauge_with_gaps: pd.Series) -> None:
        """Gap durations should match the inserted gaps."""
        filler = GapFiller()
        gaps = filler.detect_gaps(gauge_with_gaps)

        # Gaps are 5, 10, and 2 points at 1-min intervals
        durations_min = gaps["duration"].dt.total_seconds() / 60
        assert durations_min.iloc[0] == 4.0  # 5 NaN points = 4 intervals
        assert durations_min.iloc[1] == 9.0  # 10 NaN points = 9 intervals
        assert durations_min.iloc[2] == 1.0  # 2 NaN points = 1 interval


class TestGapFilling:
    """Tests for GapFiller.transform()."""

    def test_linear_fill(self, gauge_with_gaps: pd.Series) -> None:
        """Linear interpolation should fill all gaps."""
        filler = GapFiller(method="linear")
        result = filler.transform(gauge_with_gaps)

        assert result.isna().sum() == 0

    def test_ffill(self, gauge_with_gaps: pd.Series) -> None:
        """Forward fill should propagate last known value."""
        filler = GapFiller(method="ffill")
        result = filler.transform(gauge_with_gaps)

        assert result.isna().sum() == 0

    def test_max_gap_limits_fill(self) -> None:
        """Gaps larger than max_gap should remain unfilled."""
        index = pd.date_range("2026-01-01", periods=20, freq="1min")
        values = list(range(20))
        series = pd.Series(values, index=index, dtype=float)
        series.iloc[5:15] = np.nan  # 10-point gap

        filler = GapFiller(method="linear", max_gap=3)
        result = filler.transform(series)

        # Gap of 10 exceeds max_gap of 3, so NaN should remain
        assert result.iloc[5:15].isna().any()

    def test_small_gap_filled_with_max_gap(self) -> None:
        """Gaps within max_gap limit should be filled."""
        index = pd.date_range("2026-01-01", periods=20, freq="1min")
        values = list(range(20))
        series = pd.Series(values, index=index, dtype=float)
        series.iloc[5:7] = np.nan  # 2-point gap

        filler = GapFiller(method="linear", max_gap=5)
        result = filler.transform(series)

        assert result.iloc[5:7].isna().sum() == 0

    def test_expected_freq_reindex(self) -> None:
        """Setting expected_freq should create missing timestamps."""
        # Create series with missing timestamps (not NaN, just absent)
        index = pd.DatetimeIndex([
            "2026-01-01 00:00",
            "2026-01-01 00:01",
            "2026-01-01 00:02",
            # 00:03 and 00:04 missing
            "2026-01-01 00:05",
            "2026-01-01 00:06",
        ])
        series = pd.Series([10.0, 20.0, 30.0, 60.0, 70.0], index=index)

        filler = GapFiller(method="linear", expected_freq="1min")
        result = filler.transform(series)

        assert len(result) == 7  # All minutes filled

    def test_seasonal_fill(self) -> None:
        """Seasonal fill should use period-ago values."""
        n = 200
        index = pd.date_range("2026-01-01", periods=n, freq="1min")
        values = np.sin(np.linspace(0, 4 * np.pi, n)) * 50 + 100
        series = pd.Series(values, index=index, dtype=float)

        # Create gap
        series.iloc[150:155] = np.nan

        filler = GapFiller(method="seasonal", seasonal_period=50)
        result = filler.transform(series)

        assert result.iloc[150:155].isna().sum() == 0

    def test_invalid_method_raises(self) -> None:
        """Invalid method should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown fill method"):
            GapFiller(method="invalid")

    def test_empty_series(self) -> None:
        """Empty series should return empty."""
        filler = GapFiller()
        result = filler.transform(pd.Series(dtype=float))
        assert len(result) == 0
