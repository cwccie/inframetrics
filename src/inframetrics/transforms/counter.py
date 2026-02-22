"""Counter unwrap transform for SNMP-style monotonic counters.

Detects and corrects counter wraps at 32-bit (2^32) and 64-bit (2^64)
boundaries. Also handles counter resets where the value drops to zero
or near-zero after a device reboot.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

COUNTER_32_MAX: int = 2**32
COUNTER_64_MAX: int = 2**64


class CounterUnwrap:
    """Detect and fix SNMP counter wraps in monotonic counter time series.

    Parameters
    ----------
    bits : int
        Counter width — 32 or 64. If ``None``, auto-detect based on
        observed maximum value. Default ``None``.
    reset_threshold : float
        If a negative delta is smaller in magnitude than this fraction
        of the counter max, treat it as a reset rather than a wrap.
        Default ``0.5``.
    """

    def __init__(
        self,
        bits: Optional[int] = None,
        reset_threshold: float = 0.5,
    ) -> None:
        if bits is not None and bits not in (32, 64):
            raise ValueError(f"bits must be 32 or 64, got {bits}")
        self.bits = bits
        self.reset_threshold = reset_threshold

    def _detect_bits(self, series: pd.Series) -> int:
        """Auto-detect counter width from the maximum observed value."""
        max_val = series.max()
        if max_val > COUNTER_32_MAX * 0.5:
            return 64
        return 32

    def transform(self, series: pd.Series) -> pd.Series:
        """Unwrap counter values, returning cumulative corrected values.

        Parameters
        ----------
        series : pd.Series
            Raw counter values with a DatetimeIndex.

        Returns
        -------
        pd.Series
            Unwrapped counter values.
        """
        if series.empty:
            return series.copy()

        bits = self.bits if self.bits is not None else self._detect_bits(series)
        counter_max = COUNTER_32_MAX if bits == 32 else COUNTER_64_MAX

        values = series.values.astype(np.float64)
        result = np.empty_like(values)
        result[0] = values[0]
        offset: float = 0.0

        for i in range(1, len(values)):
            delta = values[i] - values[i - 1]
            if delta < 0:
                # Possible wrap or reset
                wrap_delta = counter_max + values[i] - values[i - 1]
                if values[i] < counter_max * self.reset_threshold * 0.01:
                    # Reset: value dropped to near zero
                    logger.debug(
                        "Counter reset detected at index %d: %s -> %s",
                        i,
                        values[i - 1],
                        values[i],
                    )
                    offset += values[i - 1]
                else:
                    # Wrap: add the counter max
                    logger.debug(
                        "Counter wrap (%d-bit) at index %d: %s -> %s (wrap_delta=%s)",
                        bits,
                        i,
                        values[i - 1],
                        values[i],
                        wrap_delta,
                    )
                    offset += counter_max
            result[i] = values[i] + offset

        return pd.Series(result, index=series.index, name=series.name)

    def to_deltas(self, series: pd.Series) -> pd.Series:
        """Compute per-interval deltas from a counter series, handling wraps.

        Parameters
        ----------
        series : pd.Series
            Raw counter values with a DatetimeIndex.

        Returns
        -------
        pd.Series
            Non-negative deltas between consecutive samples.
        """
        unwrapped = self.transform(series)
        deltas = unwrapped.diff()
        # First value has no delta
        deltas.iloc[0] = 0.0
        return deltas
