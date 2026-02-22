"""Seasonal decomposition for infrastructure metrics.

Extracts trend, seasonal, and residual components from time series
data. Supports daily and weekly seasonality detection common in
network traffic, CPU utilization, and other infra metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)

SeasonType = Literal["daily", "weekly", "auto"]


@dataclass
class DecompositionResult:
    """Result of seasonal decomposition.

    Attributes
    ----------
    observed : pd.Series
        Original time series.
    trend : pd.Series
        Trend component.
    seasonal : pd.Series
        Seasonal component.
    residual : pd.Series
        Residual component (observed - trend - seasonal).
    period : int
        Detected or specified seasonal period in number of samples.
    """

    observed: pd.Series
    trend: pd.Series
    seasonal: pd.Series
    residual: pd.Series
    period: int


class SeasonalDecompose:
    """Decompose time series into trend, seasonal, and residual.

    Uses a moving-average approach for trend extraction and
    period-averaging for seasonal estimation.

    Parameters
    ----------
    season_type : str
        ``"daily"``, ``"weekly"``, or ``"auto"``. Controls how
        the seasonal period is determined. Default ``"auto"``.
    period : int or None
        Explicit period in number of samples. Overrides
        ``season_type`` if provided. Default ``None``.
    trend_window : int or None
        Window size for trend smoothing (Savitzky-Golay filter).
        Must be odd. If ``None``, defaults to the seasonal period
        (or nearest odd number). Default ``None``.
    """

    def __init__(
        self,
        season_type: SeasonType = "auto",
        period: Optional[int] = None,
        trend_window: Optional[int] = None,
    ) -> None:
        self.season_type = season_type
        self._explicit_period = period
        self.trend_window = trend_window

    def _detect_period(self, series: pd.Series) -> int:
        """Detect the seasonal period from the series index."""
        if self._explicit_period is not None:
            return self._explicit_period

        if not isinstance(series.index, pd.DatetimeIndex):
            # Default assumption: 1-minute sampling, daily period
            return 1440

        # Estimate sampling interval
        diffs = series.index.to_series().diff().dropna()
        if diffs.empty:
            return 1440

        median_interval = diffs.median()

        if self.season_type == "daily" or self.season_type == "auto":
            daily_period = int(pd.Timedelta("1D") / median_interval)
            if daily_period < 2:
                daily_period = 24  # fallback
            if self.season_type == "daily":
                return daily_period

        if self.season_type == "weekly":
            weekly_period = int(pd.Timedelta("7D") / median_interval)
            return max(weekly_period, 7)

        # Auto: use daily for series shorter than 2 weeks, weekly otherwise
        total_span = series.index[-1] - series.index[0]
        if total_span > pd.Timedelta("14D"):
            weekly_period = int(pd.Timedelta("7D") / median_interval)
            return max(weekly_period, 7)

        daily_period = int(pd.Timedelta("1D") / median_interval)
        return max(daily_period, 2)

    def transform(self, series: pd.Series) -> DecompositionResult:
        """Decompose the time series into components.

        Parameters
        ----------
        series : pd.Series
            Input time series. Should not contain NaN values
            (fill gaps first).

        Returns
        -------
        DecompositionResult
            Dataclass with observed, trend, seasonal, residual,
            and period fields.
        """
        if series.empty:
            empty = pd.Series(dtype=float)
            return DecompositionResult(
                observed=series.copy(),
                trend=empty,
                seasonal=empty,
                residual=empty,
                period=0,
            )

        period = self._detect_period(series)
        logger.info("Using seasonal period = %d samples", period)

        # Trend extraction via Savitzky-Golay filter
        window = self.trend_window or period
        if window % 2 == 0:
            window += 1
        window = min(window, len(series))
        if window < 3:
            window = 3
        if window % 2 == 0:
            window -= 1

        polyorder = min(2, window - 1)
        trend_values = savgol_filter(
            series.values.astype(float),
            window_length=window,
            polyorder=polyorder,
        )
        trend = pd.Series(trend_values, index=series.index, name="trend")

        # Detrended series
        detrended = series.astype(float) - trend

        # Seasonal component: average by position within period
        n = len(detrended)
        seasonal_values = np.zeros(n)
        for i in range(period):
            positions = range(i, n, period)
            cycle_vals = [detrended.iloc[p] for p in positions]
            avg = np.nanmean(cycle_vals)
            for p in positions:
                seasonal_values[p] = avg

        seasonal = pd.Series(seasonal_values, index=series.index, name="seasonal")

        # Residual
        residual_values = series.values.astype(float) - trend_values - seasonal_values
        residual = pd.Series(residual_values, index=series.index, name="residual")

        return DecompositionResult(
            observed=series.copy(),
            trend=trend,
            seasonal=seasonal,
            residual=residual,
            period=period,
        )
