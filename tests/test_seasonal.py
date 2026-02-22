"""Tests for seasonal decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from inframetrics.transforms.seasonal import DecompositionResult, SeasonalDecompose


class TestSeasonalDecompose:
    """Tests for SeasonalDecompose.transform()."""

    def test_decomposition_returns_result(self, seasonal_daily_data: pd.Series) -> None:
        """Decomposition should return a DecompositionResult."""
        decomp = SeasonalDecompose(season_type="daily")
        result = decomp.transform(seasonal_daily_data)

        assert isinstance(result, DecompositionResult)
        assert len(result.observed) == len(seasonal_daily_data)
        assert len(result.trend) == len(seasonal_daily_data)
        assert len(result.seasonal) == len(seasonal_daily_data)
        assert len(result.residual) == len(seasonal_daily_data)

    def test_components_sum_to_observed(self, seasonal_daily_data: pd.Series) -> None:
        """Trend + seasonal + residual should equal observed."""
        decomp = SeasonalDecompose(season_type="daily")
        result = decomp.transform(seasonal_daily_data)

        reconstructed = result.trend + result.seasonal + result.residual
        np.testing.assert_allclose(
            reconstructed.values,
            result.observed.values,
            atol=0.01,
        )

    def test_daily_period_detection(self, seasonal_daily_data: pd.Series) -> None:
        """Auto-detection should find daily period for 1-min data."""
        decomp = SeasonalDecompose(season_type="daily")
        result = decomp.transform(seasonal_daily_data)

        assert result.period == 1440  # 24*60 samples per day at 1-min interval

    def test_weekly_period(self) -> None:
        """Weekly season type should use 7-day period."""
        n = 1440 * 21  # 3 weeks at 1-min intervals
        index = pd.date_range("2026-01-01", periods=n, freq="1min")
        values = 100 + 30 * np.sin(2 * np.pi * np.arange(n) / (1440 * 7))
        series = pd.Series(values, index=index, name="weekly")

        decomp = SeasonalDecompose(season_type="weekly")
        result = decomp.transform(series)

        assert result.period == 1440 * 7

    def test_explicit_period(self) -> None:
        """Explicit period should override auto-detection."""
        index = pd.date_range("2026-01-01", periods=200, freq="1min")
        values = 50 + 20 * np.sin(2 * np.pi * np.arange(200) / 50)
        series = pd.Series(values, index=index)

        decomp = SeasonalDecompose(period=50)
        result = decomp.transform(series)

        assert result.period == 50

    def test_trend_is_smooth(self, seasonal_daily_data: pd.Series) -> None:
        """Trend component should be smoother than the original."""
        decomp = SeasonalDecompose(season_type="daily")
        result = decomp.transform(seasonal_daily_data)

        # Trend should have lower variance than original
        original_var = seasonal_daily_data.var()
        trend_var = result.trend.diff().dropna().var()

        assert trend_var < original_var

    def test_seasonal_repeats(self, seasonal_daily_data: pd.Series) -> None:
        """Seasonal component should have repeating values at period intervals."""
        decomp = SeasonalDecompose(season_type="daily")
        result = decomp.transform(seasonal_daily_data)

        period = result.period
        if len(result.seasonal) > 2 * period:
            cycle1 = result.seasonal.iloc[:period].values
            cycle2 = result.seasonal.iloc[period : 2 * period].values
            np.testing.assert_allclose(cycle1, cycle2, atol=0.01)

    def test_empty_series(self) -> None:
        """Empty series should return empty result."""
        decomp = SeasonalDecompose()
        result = decomp.transform(pd.Series(dtype=float))

        assert result.period == 0
        assert len(result.trend) == 0

    def test_short_series(self) -> None:
        """Very short series should still work without errors."""
        index = pd.date_range("2026-01-01", periods=5, freq="1min")
        values = [10, 20, 30, 20, 10]
        series = pd.Series(values, index=index, dtype=float)

        decomp = SeasonalDecompose(period=5)
        result = decomp.transform(series)

        assert len(result.trend) == 5
