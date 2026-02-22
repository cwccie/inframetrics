"""Tests for outlier detection and handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inframetrics.transforms.outliers import OutlierHandler


class TestOutlierDetection:
    """Tests for OutlierHandler.detect()."""

    def test_iqr_detects_outliers(self, gauge_with_outliers: pd.Series) -> None:
        """IQR detection should flag inserted outliers."""
        handler = OutlierHandler(detection="iqr")
        mask = handler.detect(gauge_with_outliers)

        assert mask.iloc[20]   # 500.0 is an outlier
        assert mask.iloc[80]   # -50.0 is an outlier
        assert mask.iloc[150]  # 300.0 is an outlier

    def test_zscore_detects_extreme_outliers(self, gauge_with_outliers: pd.Series) -> None:
        """Z-score detection should flag extreme outliers."""
        handler = OutlierHandler(detection="zscore", threshold=3.0)
        mask = handler.detect(gauge_with_outliers)

        # 500.0 and 300.0 are far from the mean, should be detected
        assert mask.iloc[20]   # 500.0
        assert mask.iloc[150]  # 300.0

    def test_zscore_detects_with_lower_threshold(self) -> None:
        """Lower Z-score threshold should detect milder outliers."""
        index = pd.date_range("2026-01-01", periods=100, freq="1min")
        np.random.seed(42)
        values = np.random.normal(50, 5, 100)
        values[50] = 100.0  # ~10 stdev away
        values[60] = -10.0  # ~12 stdev away

        series = pd.Series(values, index=index)
        handler = OutlierHandler(detection="zscore", threshold=3.0)
        mask = handler.detect(series)

        assert mask.iloc[50]
        assert mask.iloc[60]

    def test_no_outliers(self, simple_gauge: pd.Series) -> None:
        """Clean data should have no outliers."""
        handler = OutlierHandler(detection="iqr")
        mask = handler.detect(simple_gauge)

        assert not mask.any()

    def test_nan_not_flagged(self) -> None:
        """NaN values should not be flagged as outliers."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        values = [50.0, 52.0, np.nan, 55.0, 51.0, 49.0, 53.0, np.nan, 54.0, 50.0]
        series = pd.Series(values, index=index)

        handler = OutlierHandler(detection="iqr")
        mask = handler.detect(series)

        assert not mask.iloc[2]
        assert not mask.iloc[7]

    def test_empty_series(self) -> None:
        """Empty series should return empty mask."""
        handler = OutlierHandler()
        mask = handler.detect(pd.Series(dtype=float))
        assert len(mask) == 0

    def test_zscore_zero_std(self) -> None:
        """Constant series (zero std) should flag no outliers."""
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        series = pd.Series([5.0] * 10, index=index)

        handler = OutlierHandler(detection="zscore")
        mask = handler.detect(series)
        assert not mask.any()


class TestOutlierHandling:
    """Tests for OutlierHandler.transform()."""

    def test_clip_handling(self, gauge_with_outliers: pd.Series) -> None:
        """Clip should clamp outliers to bounds."""
        handler = OutlierHandler(detection="iqr", handling="clip")
        result = handler.transform(gauge_with_outliers)

        lower, upper = handler.get_bounds(gauge_with_outliers)
        assert result.max() <= upper + 0.01
        assert result.min() >= lower - 0.01

    def test_remove_handling(self, gauge_with_outliers: pd.Series) -> None:
        """Remove should replace outliers with NaN."""
        handler = OutlierHandler(detection="iqr", handling="remove")
        result = handler.transform(gauge_with_outliers)

        assert pd.isna(result.iloc[20])
        assert pd.isna(result.iloc[80])
        assert pd.isna(result.iloc[150])

    def test_interpolate_handling(self, gauge_with_outliers: pd.Series) -> None:
        """Interpolate should replace outliers with interpolated values."""
        handler = OutlierHandler(detection="iqr", handling="interpolate")
        result = handler.transform(gauge_with_outliers)

        # Outlier positions should now have reasonable values
        assert 0 < result.iloc[20] < 100
        assert 0 < result.iloc[150] < 100
        # Should have no NaN
        assert result.isna().sum() == 0

    def test_custom_threshold(self) -> None:
        """Custom threshold should affect detection sensitivity."""
        index = pd.date_range("2026-01-01", periods=100, freq="1min")
        np.random.seed(42)
        values = np.random.normal(50, 5, 100)
        values[50] = 80.0  # Mild outlier

        series = pd.Series(values, index=index)

        # Strict threshold should detect it
        strict = OutlierHandler(detection="iqr", threshold=1.0)
        assert strict.detect(series).iloc[50]

        # Loose threshold should not
        loose = OutlierHandler(detection="iqr", threshold=10.0)
        assert not loose.detect(series).iloc[50]

    def test_get_bounds_iqr(self, simple_gauge: pd.Series) -> None:
        """get_bounds should return lower and upper for IQR."""
        handler = OutlierHandler(detection="iqr", threshold=1.5)
        lower, upper = handler.get_bounds(simple_gauge)

        assert lower < simple_gauge.min()
        assert upper > simple_gauge.max()

    def test_get_bounds_zscore(self, simple_gauge: pd.Series) -> None:
        """get_bounds should return lower and upper for Z-score."""
        handler = OutlierHandler(detection="zscore", threshold=3.0)
        lower, upper = handler.get_bounds(simple_gauge)

        assert lower < upper

    def test_invalid_detection_raises(self) -> None:
        """Invalid detection method should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown detection"):
            OutlierHandler(detection="invalid")

    def test_invalid_handling_raises(self) -> None:
        """Invalid handling method should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown handling"):
            OutlierHandler(handling="invalid")

    def test_empty_transform(self) -> None:
        """Empty series should return empty."""
        handler = OutlierHandler()
        result = handler.transform(pd.Series(dtype=float))
        assert len(result) == 0
