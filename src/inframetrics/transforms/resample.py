"""Resample time series to a target interval.

Handles counter metrics (sum or rate aggregation) and gauge metrics
(mean or last-value aggregation) differently, since using mean on a
counter delta series is meaningless and using sum on a gauge is wrong.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MetricType = Literal["gauge", "counter"]
AggMethod = Literal["mean", "sum", "last", "rate", "max", "min"]


class Resampler:
    """Resample time series data to a target interval.

    Parameters
    ----------
    target_interval : str
        Pandas frequency string, e.g. ``"5min"``, ``"1h"``, ``"1D"``.
    metric_type : str
        ``"gauge"`` or ``"counter"``. Determines the default
        aggregation method. Default ``"gauge"``.
    agg : str or None
        Explicit aggregation method. If ``None``, uses ``"mean"``
        for gauges and ``"sum"`` for counters. Default ``None``.
    fill_empty : bool
        Whether to forward-fill intervals with no data points.
        Default ``False``.
    """

    # Default aggregation per metric type
    _DEFAULT_AGG: dict[str, str] = {
        "gauge": "mean",
        "counter": "sum",
    }

    def __init__(
        self,
        target_interval: str = "5min",
        metric_type: MetricType = "gauge",
        agg: Optional[AggMethod] = None,
        fill_empty: bool = False,
    ) -> None:
        if metric_type not in ("gauge", "counter"):
            raise ValueError(f"metric_type must be 'gauge' or 'counter', got {metric_type!r}")

        self.target_interval = target_interval
        self.metric_type = metric_type
        self.agg = agg or self._DEFAULT_AGG[metric_type]
        self.fill_empty = fill_empty

    def transform(self, series: pd.Series) -> pd.Series:
        """Resample the series to the target interval.

        Parameters
        ----------
        series : pd.Series
            Input time series with DatetimeIndex.

        Returns
        -------
        pd.Series
            Resampled series.
        """
        if series.empty:
            return series.copy()

        resampler = series.resample(self.target_interval)

        if self.agg == "mean":
            result = resampler.mean()
        elif self.agg == "sum":
            result = resampler.sum(min_count=1)
        elif self.agg == "last":
            result = resampler.last()
        elif self.agg == "max":
            result = resampler.max()
        elif self.agg == "min":
            result = resampler.min()
        elif self.agg == "rate":
            # Rate = sum of deltas / interval duration in seconds
            interval_secs = pd.Timedelta(self.target_interval).total_seconds()
            result = resampler.sum(min_count=1) / interval_secs
        else:
            raise ValueError(f"Unknown aggregation method: {self.agg!r}")

        if self.fill_empty:
            result = result.ffill()

        logger.debug(
            "Resampled %d points -> %d points at %s (%s)",
            len(series),
            len(result),
            self.target_interval,
            self.agg,
        )
        return result

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resample all columns in a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame with DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Resampled DataFrame.
        """
        if df.empty:
            return df.copy()

        return pd.DataFrame(
            {col: self.transform(df[col]) for col in df.columns},
        )
