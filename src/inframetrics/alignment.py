"""Align multiple time series to common timestamps.

When correlating metrics from different sources (e.g., CPU utilization
from one system and network throughput from another), timestamps rarely
match exactly. This module aligns series to a common time grid.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

AlignMethod = Literal["outer", "inner", "union", "intersection"]


def align_series(
    series_list: Sequence[pd.Series],
    method: AlignMethod = "outer",
    target_freq: Optional[str] = None,
    fill: Literal["ffill", "linear", "none"] = "linear",
) -> pd.DataFrame:
    """Align multiple time series to common timestamps.

    Parameters
    ----------
    series_list : sequence of pd.Series
        Time series with DatetimeIndex. Each series should have a
        unique ``name`` attribute for column identification.
    method : str
        How to join indices: ``"outer"`` (union of all timestamps,
        default), ``"inner"`` (intersection only), ``"union"``
        (alias for outer), ``"intersection"`` (alias for inner).
    target_freq : str or None
        If provided, resample to this frequency after alignment
        (e.g., ``"1min"``). Default ``None``.
    fill : str
        How to fill NaN values created by alignment:
        ``"ffill"`` (forward fill), ``"linear"`` (interpolation),
        ``"none"`` (leave NaN). Default ``"linear"``.

    Returns
    -------
    pd.DataFrame
        DataFrame with all series aligned to common timestamps.
    """
    if not series_list:
        return pd.DataFrame()

    # Normalize method names
    join = method
    if join == "union":
        join = "outer"
    elif join == "intersection":
        join = "inner"

    # Assign default names if missing
    named_series = []
    for i, s in enumerate(series_list):
        if s.name is None:
            s = s.copy()
            s.name = f"series_{i}"
        named_series.append(s)

    # Build DataFrame via successive joins
    result = pd.DataFrame(named_series[0])
    for s in named_series[1:]:
        result = result.join(pd.DataFrame(s), how=join)

    # Resample to target frequency if requested
    if target_freq is not None:
        new_index = pd.date_range(
            start=result.index.min(),
            end=result.index.max(),
            freq=target_freq,
        )
        result = result.reindex(result.index.union(new_index)).sort_index()
        # Remove duplicates from union
        result = result[~result.index.duplicated(keep="first")]

    # Fill gaps
    if fill == "ffill":
        result = result.ffill()
    elif fill == "linear":
        result = result.interpolate(method="linear")
    # "none" leaves NaN

    # If we added extra timestamps for resampling, re-restrict
    if target_freq is not None:
        new_index = pd.date_range(
            start=result.index.min(),
            end=result.index.max(),
            freq=target_freq,
        )
        result = result.reindex(new_index)

    logger.debug("Aligned %d series -> %d rows", len(series_list), len(result))
    return result
