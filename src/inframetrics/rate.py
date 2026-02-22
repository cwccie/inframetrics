"""Per-second rate computation from counter time series.

Computes the derivative (change per second) of monotonic counter
values, correctly handling counter wraps and resets. This is the
standard way to convert raw SNMP counters (like ifInOctets) to
throughput (bytes/sec, bits/sec).
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from inframetrics.transforms.counter import CounterUnwrap

logger = logging.getLogger(__name__)


def compute_rate(
    series: pd.Series,
    bits: Optional[int] = None,
    max_rate: Optional[float] = None,
    unwrap: bool = True,
) -> pd.Series:
    """Compute per-second rate from a counter time series.

    Parameters
    ----------
    series : pd.Series
        Raw counter values with a DatetimeIndex.
    bits : int or None
        Counter width for unwrapping (32 or 64). Auto-detected if
        ``None``. Default ``None``.
    max_rate : float or None
        Maximum plausible rate. Values above this are clipped.
        Useful for capping at interface speed (e.g., 1.25e9 for
        10 Gbps). Default ``None``.
    unwrap : bool
        Whether to unwrap counters before computing rate. Set to
        ``False`` if the series is already unwrapped. Default ``True``.

    Returns
    -------
    pd.Series
        Per-second rate values. The first sample is set to 0.
    """
    if series.empty:
        return series.copy()

    if unwrap:
        unwrapper = CounterUnwrap(bits=bits)
        values = unwrapper.transform(series)
    else:
        values = series.copy()

    # Compute delta values
    deltas = values.diff()

    # Compute delta time in seconds
    time_index = series.index.to_series()
    dt_seconds = time_index.diff().dt.total_seconds()

    # Rate = delta_value / delta_time
    rate = deltas / dt_seconds

    # First value has no rate
    rate.iloc[0] = 0.0

    # Replace any negative rates (shouldn't happen after unwrap, but
    # can occur on reset) with 0
    rate = rate.clip(lower=0.0)

    # Cap at maximum plausible rate
    if max_rate is not None:
        n_capped = (rate > max_rate).sum()
        if n_capped > 0:
            logger.info("Capped %d rate values at max_rate=%.2f", n_capped, max_rate)
        rate = rate.clip(upper=max_rate)

    rate.name = f"{series.name}_rate" if series.name else "rate"
    return rate
