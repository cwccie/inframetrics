"""Gap detection and filling for time series with missing data points.

Infrastructure metrics often have gaps from collection failures, agent
restarts, or maintenance windows. This module detects gaps and fills
them using configurable strategies.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FillMethod = Literal["ffill", "linear", "seasonal"]


class GapFiller:
    """Detect and fill gaps in time series data.

    Parameters
    ----------
    method : str
        Fill strategy: ``"ffill"`` (forward fill), ``"linear"``
        (linear interpolation), or ``"seasonal"`` (seasonal
        interpolation using period-ago values). Default ``"linear"``.
    max_gap : int or None
        Maximum number of consecutive missing points to fill.
        Gaps larger than this are left as NaN. ``None`` means fill
        all gaps regardless of size. Default ``None``.
    expected_freq : str or None
        Expected sampling frequency (e.g., ``"1min"``, ``"5min"``).
        If provided, the series is reindexed to this frequency before
        filling. Default ``None``.
    seasonal_period : int
        Number of samples in one seasonal cycle, used when
        ``method="seasonal"``. Default ``1440`` (one day at 1-min
        intervals).
    """

    def __init__(
        self,
        method: FillMethod = "linear",
        max_gap: Optional[int] = None,
        expected_freq: Optional[str] = None,
        seasonal_period: int = 1440,
    ) -> None:
        if method not in ("ffill", "linear", "seasonal"):
            raise ValueError(f"Unknown fill method: {method!r}")
        self.method = method
        self.max_gap = max_gap
        self.expected_freq = expected_freq
        self.seasonal_period = seasonal_period

    def detect_gaps(self, series: pd.Series) -> pd.DataFrame:
        """Find gaps in the time series.

        Returns a DataFrame with columns ``start``, ``end``, and
        ``duration`` for each detected gap.
        """
        if series.empty:
            return pd.DataFrame(columns=["start", "end", "duration"])

        is_null = series.isna()
        if not is_null.any():
            return pd.DataFrame(columns=["start", "end", "duration"])

        # Identify contiguous groups of NaN
        groups = (is_null != is_null.shift()).cumsum()
        gap_groups = groups[is_null]

        records = []
        for _, group in gap_groups.groupby(gap_groups):
            start = group.index[0]
            end = group.index[-1]
            records.append(
                {
                    "start": start,
                    "end": end,
                    "duration": end - start,
                }
            )

        return pd.DataFrame(records)

    def transform(self, series: pd.Series) -> pd.Series:
        """Fill gaps in the time series.

        Parameters
        ----------
        series : pd.Series
            Input series with a DatetimeIndex, potentially containing
            NaN values or irregular timestamps.

        Returns
        -------
        pd.Series
            Series with gaps filled according to the configured method.
        """
        if series.empty:
            return series.copy()

        result = series.copy()

        # Reindex to expected frequency if specified
        if self.expected_freq is not None:
            full_index = pd.date_range(
                start=result.index.min(),
                end=result.index.max(),
                freq=self.expected_freq,
            )
            result = result.reindex(full_index)

        gap_info = self.detect_gaps(result)
        n_gaps = len(gap_info)
        if n_gaps > 0:
            total_missing = result.isna().sum()
            logger.info("Detected %d gap(s) covering %d missing points", n_gaps, total_missing)

        if self.method == "ffill":
            result = result.ffill(limit=self.max_gap)
        elif self.method == "linear":
            result = result.interpolate(method="linear", limit=self.max_gap)
        elif self.method == "seasonal":
            result = self._seasonal_fill(result)

        return result

    def _seasonal_fill(self, series: pd.Series) -> pd.Series:
        """Fill gaps using values from the previous seasonal period."""
        result = series.copy()
        is_null = result.isna()

        for idx in result.index[is_null]:
            pos = result.index.get_loc(idx)
            if isinstance(pos, slice):
                pos = pos.start
            lookback = pos - self.seasonal_period
            if lookback >= 0:
                result.iloc[pos] = result.iloc[lookback]

        # Enforce max_gap: re-null gaps exceeding the limit
        if self.max_gap is not None:
            groups = (is_null != is_null.shift()).cumsum()
            gap_groups = groups[is_null]
            for _, group in gap_groups.groupby(gap_groups):
                if len(group) > self.max_gap:
                    result.loc[group.index] = np.nan

        return result
