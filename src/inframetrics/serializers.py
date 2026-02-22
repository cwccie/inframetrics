"""Serialization helpers for processed time series data.

Export processed metrics to CSV or JSON formats suitable for
dashboards, databases, or further analysis.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


def to_csv(
    data: Union[pd.Series, pd.DataFrame],
    path: Union[str, Path],
    date_format: str = "%Y-%m-%dT%H:%M:%S",
    float_format: Optional[str] = "%.6f",
) -> Path:
    """Write time series data to a CSV file.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        Data to export.
    path : str or Path
        Output file path.
    date_format : str
        strftime format for the datetime index. Default ISO 8601.
    float_format : str or None
        Format string for float values. Default ``"%.6f"``.

    Returns
    -------
    Path
        Resolved path to the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, pd.Series):
        data = data.to_frame()

    data.to_csv(path, date_format=date_format, float_format=float_format)
    logger.info("Wrote %d rows to %s", len(data), path)
    return path.resolve()


def to_json(
    data: Union[pd.Series, pd.DataFrame],
    path: Optional[Union[str, Path]] = None,
    orient: str = "records",
    date_format: str = "iso",
) -> Union[str, Path]:
    """Convert time series data to JSON.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        Data to export.
    path : str, Path, or None
        Output file path. If ``None``, returns JSON string instead
        of writing to file.
    orient : str
        Pandas JSON orientation. Default ``"records"``.
    date_format : str
        Date format for JSON serialization. Default ``"iso"``.

    Returns
    -------
    str or Path
        JSON string if ``path`` is ``None``, otherwise the resolved
        file path.
    """
    if isinstance(data, pd.Series):
        data = data.to_frame()

    # Reset index so timestamps appear as a column
    df_export = data.reset_index()
    # Rename index column if it's the default
    if df_export.columns[0] == "index":
        df_export = df_export.rename(columns={"index": "timestamp"})

    json_str = df_export.to_json(orient=orient, date_format=date_format, default_handler=str)

    if path is None:
        return json_str

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Pretty-print when writing to file
    parsed = json.loads(json_str)
    path.write_text(json.dumps(parsed, indent=2))
    logger.info("Wrote %d rows as JSON to %s", len(data), path)
    return path.resolve()
