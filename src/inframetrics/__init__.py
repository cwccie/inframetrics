"""inframetrics — Time series preprocessing for infrastructure metrics.

Handles counter wraps, maintenance windows, seasonal decomposition,
and domain-specific transforms that generic time series libraries miss.
"""

from inframetrics.alignment import align_series
from inframetrics.pipeline import MetricsPipeline
from inframetrics.rate import compute_rate
from inframetrics.serializers import to_csv, to_json
from inframetrics.transforms.counter import CounterUnwrap
from inframetrics.transforms.gaps import GapFiller
from inframetrics.transforms.outliers import OutlierHandler
from inframetrics.transforms.resample import Resampler
from inframetrics.transforms.seasonal import SeasonalDecompose

__version__ = "0.1.0"

__all__ = [
    "MetricsPipeline",
    "CounterUnwrap",
    "GapFiller",
    "OutlierHandler",
    "Resampler",
    "SeasonalDecompose",
    "compute_rate",
    "align_series",
    "to_csv",
    "to_json",
]
