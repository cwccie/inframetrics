"""Outlier detection and handling for infrastructure metrics.

Supports IQR-based and Z-score-based detection with configurable
handling strategies: clip to bounds, remove (replace with NaN),
or interpolate over outlier regions.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DetectionMethod = Literal["iqr", "zscore"]
HandleMethod = Literal["clip", "remove", "interpolate"]


class OutlierHandler:
    """Detect and handle outliers in time series data.

    Parameters
    ----------
    detection : str
        Detection method: ``"iqr"`` (interquartile range) or
        ``"zscore"`` (standard-deviation based). Default ``"iqr"``.
    handling : str
        How to treat detected outliers: ``"clip"`` (clamp to bounds),
        ``"remove"`` (replace with NaN), or ``"interpolate"``
        (replace with linear interpolation). Default ``"clip"``.
    threshold : float
        For IQR: multiplier on IQR to set bounds (default ``1.5``).
        For Z-score: number of standard deviations (default ``3.0``).
    """

    def __init__(
        self,
        detection: DetectionMethod = "iqr",
        handling: HandleMethod = "clip",
        threshold: Optional[float] = None,
    ) -> None:
        if detection not in ("iqr", "zscore"):
            raise ValueError(f"Unknown detection method: {detection!r}")
        if handling not in ("clip", "remove", "interpolate"):
            raise ValueError(f"Unknown handling method: {handling!r}")

        self.detection = detection
        self.handling = handling

        if threshold is None:
            self.threshold = 1.5 if detection == "iqr" else 3.0
        else:
            self.threshold = threshold

    def detect(self, series: pd.Series) -> pd.Series:
        """Return a boolean mask where ``True`` indicates an outlier.

        Parameters
        ----------
        series : pd.Series
            Numeric time series.

        Returns
        -------
        pd.Series
            Boolean mask aligned with input index.
        """
        if series.empty:
            return pd.Series(dtype=bool)

        clean = series.dropna()
        if len(clean) < 4:
            return pd.Series(False, index=series.index)

        if self.detection == "iqr":
            q1 = clean.quantile(0.25)
            q3 = clean.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.threshold * iqr
            upper = q3 + self.threshold * iqr
            mask = (series < lower) | (series > upper)
        else:
            mean = clean.mean()
            std = clean.std()
            if std == 0:
                return pd.Series(False, index=series.index)
            z_scores = (series - mean).abs() / std
            mask = z_scores > self.threshold

        # NaN positions are not outliers
        mask = mask & series.notna()

        n_outliers = mask.sum()
        if n_outliers > 0:
            logger.info(
                "Detected %d outlier(s) using %s (threshold=%.2f)",
                n_outliers,
                self.detection,
                self.threshold,
            )
        return mask

    def transform(self, series: pd.Series) -> pd.Series:
        """Detect and handle outliers in the series.

        Parameters
        ----------
        series : pd.Series
            Numeric time series.

        Returns
        -------
        pd.Series
            Series with outliers handled per the configured strategy.
        """
        if series.empty:
            return series.copy()

        mask = self.detect(series)
        result = series.copy()

        if not mask.any():
            return result

        if self.handling == "clip":
            clean = series.dropna()
            if self.detection == "iqr":
                q1 = clean.quantile(0.25)
                q3 = clean.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.threshold * iqr
                upper = q3 + self.threshold * iqr
            else:
                mean = clean.mean()
                std = clean.std()
                lower = mean - self.threshold * std
                upper = mean + self.threshold * std
            result = result.clip(lower=lower, upper=upper)

        elif self.handling == "remove":
            result[mask] = np.nan

        elif self.handling == "interpolate":
            result[mask] = np.nan
            result = result.interpolate(method="linear")

        return result

    def get_bounds(self, series: pd.Series) -> tuple[float, float]:
        """Compute the lower and upper outlier bounds.

        Returns
        -------
        tuple[float, float]
            (lower_bound, upper_bound)
        """
        clean = series.dropna()
        if self.detection == "iqr":
            q1 = clean.quantile(0.25)
            q3 = clean.quantile(0.75)
            iqr = q3 - q1
            return (q1 - self.threshold * iqr, q3 + self.threshold * iqr)
        else:
            mean = clean.mean()
            std = clean.std()
            return (mean - self.threshold * std, mean + self.threshold * std)
