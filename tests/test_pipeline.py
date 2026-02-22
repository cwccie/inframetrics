"""Tests for the MetricsPipeline chainable API."""

from __future__ import annotations

import pandas as pd

from inframetrics.pipeline import MetricsPipeline


class TestMetricsPipeline:
    """Tests for MetricsPipeline."""

    def test_empty_pipeline(self, simple_gauge: pd.Series) -> None:
        """Empty pipeline should pass data through unchanged."""
        pipeline = MetricsPipeline()
        result = pipeline.run(simple_gauge)

        pd.testing.assert_series_equal(result, simple_gauge)

    def test_single_step(self, gauge_with_gaps: pd.Series) -> None:
        """Pipeline with one step should apply that step."""
        pipeline = MetricsPipeline().fill_gaps(method="linear")
        result = pipeline.run(gauge_with_gaps)

        assert result.isna().sum() == 0

    def test_chaining(self, gauge_with_outliers: pd.Series) -> None:
        """Multiple steps should be applied in order."""
        pipeline = (
            MetricsPipeline()
            .remove_outliers(detection="iqr", handling="interpolate")
            .resample("5min")
        )
        result = pipeline.run(gauge_with_outliers)

        # Should be resampled to 5-min intervals
        assert len(result) < len(gauge_with_outliers)
        # Should have no extreme outliers
        assert result.max() < 200

    def test_counter_pipeline(self, counter_with_wraps_32: pd.Series) -> None:
        """Full counter pipeline: unwrap -> resample."""
        pipeline = (
            MetricsPipeline(name="counter_pipe")
            .counter_unwrap(bits=32)
            .resample("5min", metric_type="gauge", agg="last")
        )
        result = pipeline.run(counter_with_wraps_32)

        # Should be monotonically increasing after unwrap
        deltas = result.diff().dropna()
        assert (deltas >= 0).all()

    def test_full_pipeline(self, gauge_with_gaps: pd.Series) -> None:
        """Pipeline with all standard steps."""
        pipeline = (
            MetricsPipeline()
            .fill_gaps(method="linear")
            .remove_outliers()
            .resample("5min")
        )
        result = pipeline.run(gauge_with_gaps)

        assert result.isna().sum() == 0
        assert len(result) < len(gauge_with_gaps)

    def test_custom_step(self, simple_gauge: pd.Series) -> None:
        """add_step should integrate custom transforms."""
        pipeline = MetricsPipeline().add_step(
            "double", lambda s: s * 2
        )
        result = pipeline.run(simple_gauge)

        pd.testing.assert_series_equal(result, simple_gauge * 2)

    def test_dataframe_support(self) -> None:
        """Pipeline should handle DataFrames."""
        index = pd.date_range("2026-01-01", periods=20, freq="1min")
        df = pd.DataFrame(
            {"cpu": range(20), "mem": range(100, 120)},
            index=index,
            dtype=float,
        )

        pipeline = MetricsPipeline().resample("5min")
        result = pipeline.run(df)

        assert isinstance(result, pd.DataFrame)
        assert "cpu" in result.columns
        assert "mem" in result.columns

    def test_repr(self) -> None:
        """Pipeline repr should show step names."""
        pipeline = MetricsPipeline("test").counter_unwrap().fill_gaps().resample("5min")
        r = repr(pipeline)

        assert "test" in r
        assert "counter_unwrap" in r
        assert "fill_gaps" in r
        assert "resample" in r

    def test_len(self) -> None:
        """Pipeline length should reflect number of steps."""
        pipeline = MetricsPipeline()
        assert len(pipeline) == 0

        pipeline.fill_gaps().remove_outliers()
        assert len(pipeline) == 2

    def test_steps_property(self) -> None:
        """steps property should return list of step names."""
        pipeline = MetricsPipeline().counter_unwrap().fill_gaps()
        assert pipeline.steps == ["counter_unwrap", "fill_gaps"]
