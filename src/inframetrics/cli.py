"""Command-line interface for inframetrics.

Provides a simple CLI for processing CSV files containing
infrastructure time series data.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import pandas as pd

from inframetrics.pipeline import MetricsPipeline
from inframetrics.serializers import to_csv, to_json

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="inframetrics")
def cli() -> None:
    """inframetrics -- Time series preprocessing for infrastructure metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@cli.command()
@click.argument("csv_file", type=click.Path(exists=True, path_type=Path))
@click.option("--unwrap", is_flag=True, help="Apply counter unwrap.")
@click.option(
    "--fill-gaps", is_flag=True, help="Fill gaps via linear interpolation."
)
@click.option(
    "--fill-method",
    type=click.Choice(["ffill", "linear", "seasonal"]),
    default="linear",
    help="Gap fill method (default: linear).",
)
@click.option(
    "--remove-outliers",
    is_flag=True,
    help="Remove outliers via IQR clipping.",
)
@click.option(
    "--resample",
    "resample_interval",
    type=str,
    default=None,
    help="Resample interval (e.g. 5min).",
)
@click.option(
    "--metric-type",
    type=click.Choice(["gauge", "counter"]),
    default="gauge",
    help="Metric type for resampling.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file (CSV or JSON by extension).",
)
@click.option(
    "--column",
    "-c",
    type=str,
    default=None,
    help="Column to process (default: first numeric).",
)
@click.option(
    "--timestamp-col",
    type=str,
    default=None,
    help="Timestamp column name (default: first column).",
)
def process(
    csv_file: Path,
    unwrap: bool,
    fill_gaps: bool,
    fill_method: str,
    remove_outliers: bool,
    resample_interval: str | None,
    metric_type: str,
    output: Path | None,
    column: str | None,
    timestamp_col: str | None,
) -> None:
    """Process a CSV file containing time series metrics."""
    # Read CSV
    df = pd.read_csv(csv_file)

    # Parse timestamps
    if timestamp_col:
        ts_col = timestamp_col
    else:
        ts_col = df.columns[0]

    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df.set_index(ts_col).sort_index()

    # Select column
    if column:
        if column not in df.columns:
            click.echo(
                f"Error: column {column!r} not found. "
                f"Available: {list(df.columns)}",
                err=True,
            )
            sys.exit(1)
        series = df[column]
    else:
        numeric_cols = df.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            click.echo("Error: no numeric columns found.", err=True)
            sys.exit(1)
        series = df[numeric_cols[0]]

    click.echo(
        f"Processing {len(series)} data points "
        f"from column '{series.name}'"
    )

    # Build pipeline
    pipeline = MetricsPipeline(name="cli")

    if unwrap:
        pipeline.counter_unwrap()
        click.echo("  + counter unwrap")

    if fill_gaps:
        pipeline.fill_gaps(method=fill_method)
        click.echo(f"  + fill gaps ({fill_method})")

    if remove_outliers:
        pipeline.remove_outliers()
        click.echo("  + remove outliers (IQR clip)")

    if resample_interval:
        pipeline.resample(
            target_interval=resample_interval,
            metric_type=metric_type,
        )
        click.echo(f"  + resample to {resample_interval} ({metric_type})")

    if len(pipeline) == 0:
        click.echo(
            "Warning: no transforms specified. "
            "Use --unwrap, --fill-gaps, etc."
        )

    result = pipeline.run(series)
    click.echo(f"Result: {len(result)} data points")

    # Output
    if output is None:
        click.echo(result.to_string())
    elif output.suffix == ".json":
        to_json(result, output)
        click.echo(f"Written to {output}")
    else:
        to_csv(result, output)
        click.echo(f"Written to {output}")
