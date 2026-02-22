"""Tests for time series resampling."""

from __future__ import annotations

import pandas as pd
import pytest

from inframetrics.transforms.resample import Resampler


class TestResampler:
    """Tests for Resampler.transform()."""

    def test_gauge_mean_resample(self) -> None:
        """Gauge resampling should default to mean aggregation."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        series = pd.Series(values, index=index)

        resampler = Resampler(target_interval="5min", metric_type="gauge")
        result = resampler.transform(series)

        assert len(result) == 2
        assert result.iloc[0] == pytest.approx(30.0)  # mean of 10-50
        assert result.iloc[1] == pytest.approx(80.0)  # mean of 60-100

    def test_counter_sum_resample(self) -> None:
        """Counter resampling should default to sum aggregation."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = [100.0] * 10
        series = pd.Series(values, index=index)

        resampler = Resampler(target_interval="5min", metric_type="counter")
        result = resampler.transform(series)

        assert len(result) == 2
        assert result.iloc[0] == pytest.approx(500.0)
        assert result.iloc[1] == pytest.approx(500.0)

    def test_rate_aggregation(self) -> None:
        """Rate aggregation should compute sum / interval_seconds."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = [60.0] * 10  # 60 per minute
        series = pd.Series(values, index=index)

        resampler = Resampler(target_interval="5min", metric_type="counter", agg="rate")
        result = resampler.transform(series)

        # 300 total / 300 seconds = 1.0 per second
        assert result.iloc[0] == pytest.approx(1.0)

    def test_last_aggregation(self) -> None:
        """Last-value aggregation should take the last sample."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = list(range(10))
        series = pd.Series(values, index=index, dtype=float)

        resampler = Resampler(target_interval="5min", metric_type="gauge", agg="last")
        result = resampler.transform(series)

        assert result.iloc[0] == 4.0
        assert result.iloc[1] == 9.0

    def test_max_aggregation(self) -> None:
        """Max aggregation should take the max per interval."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = [1, 5, 3, 2, 4, 6, 8, 7, 10, 9]
        series = pd.Series(values, index=index, dtype=float)

        resampler = Resampler(target_interval="5min", metric_type="gauge", agg="max")
        result = resampler.transform(series)

        assert result.iloc[0] == 5.0
        assert result.iloc[1] == 10.0

    def test_fill_empty_intervals(self) -> None:
        """fill_empty should forward-fill empty intervals."""
        index = pd.DatetimeIndex([
            "2026-01-01 00:00",
            "2026-01-01 00:01",
            # 00:05 to 00:09 gap
            "2026-01-01 00:10",
            "2026-01-01 00:11",
        ])
        series = pd.Series([10.0, 20.0, 30.0, 40.0], index=index)

        resampler = Resampler(target_interval="5min", metric_type="gauge", fill_empty=True)
        result = resampler.transform(series)

        assert not result.isna().any()

    def test_invalid_metric_type_raises(self) -> None:
        """Invalid metric type should raise ValueError."""
        with pytest.raises(ValueError, match="metric_type"):
            Resampler(metric_type="histogram")

    def test_empty_series(self) -> None:
        """Empty series should return empty."""
        resampler = Resampler()
        result = resampler.transform(pd.Series(dtype=float))
        assert len(result) == 0

    def test_dataframe_transform(self) -> None:
        """transform_dataframe should resample all columns."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        df = pd.DataFrame(
            {"cpu": range(10), "mem": range(100, 110)},
            index=index,
            dtype=float,
        )

        resampler = Resampler(target_interval="5min", metric_type="gauge")
        result = resampler.transform_dataframe(df)

        assert len(result) == 2
        assert "cpu" in result.columns
        assert "mem" in result.columns
