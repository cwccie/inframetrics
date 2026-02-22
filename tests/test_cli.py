"""CLI smoke tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from inframetrics.cli import cli


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Create a sample CSV file for CLI testing."""
    index = pd.date_range("2026-01-01", periods=100, freq="1min")
    df = pd.DataFrame(
        {"timestamp": index, "value": range(100)},
    )
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def counter_csv(tmp_path: Path) -> Path:
    """Create a CSV with counter data."""
    index = pd.date_range("2026-01-01", periods=50, freq="1min")
    values = [i * 1000 for i in range(50)]
    df = pd.DataFrame({"timestamp": index, "octets": values})
    path = tmp_path / "counter.csv"
    df.to_csv(path, index=False)
    return path


class TestCLI:
    """CLI integration tests."""

    def test_help(self) -> None:
        """--help should exit cleanly."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "inframetrics" in result.output

    def test_process_help(self) -> None:
        """process --help should show options."""
        runner = CliRunner()
        result = runner.invoke(cli, ["process", "--help"])
        assert result.exit_code == 0
        assert "--unwrap" in result.output
        assert "--fill-gaps" in result.output

    def test_process_basic(self, sample_csv: Path) -> None:
        """Basic processing with no transforms."""
        runner = CliRunner()
        result = runner.invoke(cli, ["process", str(sample_csv)])
        assert result.exit_code == 0
        assert "100 data points" in result.output

    def test_process_with_resample(self, sample_csv: Path) -> None:
        """Processing with resample option."""
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--resample", "5min",
        ])
        assert result.exit_code == 0
        assert "resample" in result.output.lower()

    def test_process_with_fill_gaps(self, sample_csv: Path) -> None:
        """Processing with gap filling."""
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--fill-gaps",
        ])
        assert result.exit_code == 0

    def test_process_output_csv(self, sample_csv: Path, tmp_path: Path) -> None:
        """Processing with CSV output."""
        output = tmp_path / "output.csv"
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--resample", "10min",
            "-o", str(output),
        ])
        assert result.exit_code == 0
        assert output.exists()

    def test_process_output_json(self, sample_csv: Path, tmp_path: Path) -> None:
        """Processing with JSON output."""
        output = tmp_path / "output.json"
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--resample", "10min",
            "-o", str(output),
        ])
        assert result.exit_code == 0
        assert output.exists()

    def test_process_counter_unwrap(self, counter_csv: Path) -> None:
        """Processing with counter unwrap."""
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(counter_csv),
            "--unwrap",
            "--column", "octets",
        ])
        assert result.exit_code == 0
        assert "counter unwrap" in result.output

    def test_process_invalid_column(self, sample_csv: Path) -> None:
        """Invalid column name should error."""
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--column", "nonexistent",
        ])
        assert result.exit_code != 0

    def test_process_all_transforms(self, sample_csv: Path) -> None:
        """All transforms applied together."""
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process", str(sample_csv),
            "--unwrap",
            "--fill-gaps",
            "--remove-outliers",
            "--resample", "5min",
        ])
        assert result.exit_code == 0
