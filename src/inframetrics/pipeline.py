"""Chainable preprocessing pipeline for infrastructure metrics.

Provides a fluent API for composing multiple transforms into a
single pipeline that can be applied to any pandas Series or
DataFrame.

Example
-------
>>> pipeline = (
...     MetricsPipeline()
...     .counter_unwrap()
...     .fill_gaps()
...     .remove_outliers()
...     .resample("5min")
... )
>>> result = pipeline.run(raw_series)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import pandas as pd

from inframetrics.transforms.counter import CounterUnwrap
from inframetrics.transforms.gaps import GapFiller
from inframetrics.transforms.outliers import OutlierHandler
from inframetrics.transforms.resample import Resampler

logger = logging.getLogger(__name__)


@dataclass
class _Step:
    """A single transform step in the pipeline."""

    name: str
    fn: Callable[[pd.Series], pd.Series]
    kwargs: dict[str, Any] = field(default_factory=dict)


class MetricsPipeline:
    """Chainable preprocessing pipeline for time series data.

    Build a pipeline by chaining transform methods, then call
    ``run()`` to apply all transforms in order.

    Parameters
    ----------
    name : str
        Optional name for the pipeline (used in logging).
    """

    def __init__(self, name: str = "pipeline") -> None:
        self.name = name
        self._steps: list[_Step] = []

    def __repr__(self) -> str:
        step_names = " -> ".join(s.name for s in self._steps) or "(empty)"
        return f"MetricsPipeline({self.name!r}, steps=[{step_names}])"

    def __len__(self) -> int:
        return len(self._steps)

    def counter_unwrap(
        self,
        bits: Optional[int] = None,
        reset_threshold: float = 0.5,
    ) -> MetricsPipeline:
        """Add a counter unwrap step.

        Parameters
        ----------
        bits : int or None
            Counter width (32 or 64). Auto-detect if ``None``.
        reset_threshold : float
            Reset detection threshold.

        Returns
        -------
        MetricsPipeline
            Self, for chaining.
        """
        transform = CounterUnwrap(bits=bits, reset_threshold=reset_threshold)
        self._steps.append(_Step(name="counter_unwrap", fn=transform.transform))
        return self

    def fill_gaps(
        self,
        method: str = "linear",
        max_gap: Optional[int] = None,
        expected_freq: Optional[str] = None,
    ) -> MetricsPipeline:
        """Add a gap-filling step.

        Parameters
        ----------
        method : str
            Fill strategy: "ffill", "linear", or "seasonal".
        max_gap : int or None
            Maximum gap size to fill.
        expected_freq : str or None
            Expected sampling frequency.

        Returns
        -------
        MetricsPipeline
            Self, for chaining.
        """
        filler = GapFiller(method=method, max_gap=max_gap, expected_freq=expected_freq)
        self._steps.append(_Step(name="fill_gaps", fn=filler.transform))
        return self

    def remove_outliers(
        self,
        detection: str = "iqr",
        handling: str = "clip",
        threshold: Optional[float] = None,
    ) -> MetricsPipeline:
        """Add an outlier-handling step.

        Parameters
        ----------
        detection : str
            Detection method: "iqr" or "zscore".
        handling : str
            Handling strategy: "clip", "remove", or "interpolate".
        threshold : float or None
            Detection threshold.

        Returns
        -------
        MetricsPipeline
            Self, for chaining.
        """
        handler = OutlierHandler(detection=detection, handling=handling, threshold=threshold)
        self._steps.append(_Step(name="remove_outliers", fn=handler.transform))
        return self

    def resample(
        self,
        target_interval: str = "5min",
        metric_type: str = "gauge",
        agg: Optional[str] = None,
    ) -> MetricsPipeline:
        """Add a resampling step.

        Parameters
        ----------
        target_interval : str
            Target frequency (e.g., ``"5min"``).
        metric_type : str
            ``"gauge"`` or ``"counter"``.
        agg : str or None
            Aggregation method.

        Returns
        -------
        MetricsPipeline
            Self, for chaining.
        """
        resampler = Resampler(
            target_interval=target_interval,
            metric_type=metric_type,
            agg=agg,
        )
        self._steps.append(_Step(name="resample", fn=resampler.transform))
        return self

    def add_step(
        self,
        name: str,
        fn: Callable[[pd.Series], pd.Series],
    ) -> MetricsPipeline:
        """Add a custom transform step.

        Parameters
        ----------
        name : str
            Step name for logging.
        fn : callable
            Function that takes a pd.Series and returns a pd.Series.

        Returns
        -------
        MetricsPipeline
            Self, for chaining.
        """
        self._steps.append(_Step(name=name, fn=fn))
        return self

    def run(self, data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Apply all pipeline steps to the input data.

        Parameters
        ----------
        data : pd.Series or pd.DataFrame
            Input time series data.

        Returns
        -------
        pd.Series or pd.DataFrame
            Transformed data.
        """
        if isinstance(data, pd.DataFrame):
            return self._run_dataframe(data)
        return self._run_series(data)

    def _run_series(self, series: pd.Series) -> pd.Series:
        """Apply pipeline steps to a single Series."""
        result = series.copy()
        for step in self._steps:
            logger.debug("[%s] Running step: %s", self.name, step.name)
            result = step.fn(result)
        return result

    def _run_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply pipeline steps to each column of a DataFrame."""
        result = pd.DataFrame(index=df.index)
        for col in df.columns:
            result[col] = self._run_series(df[col])
        return result

    @property
    def steps(self) -> list[str]:
        """Return the list of step names."""
        return [s.name for s in self._steps]
