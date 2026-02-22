# inframetrics

**Time series preprocessing for infrastructure metrics.**

Infrastructure metrics have unique challenges that generic time series libraries don't address:

- **Counter wraps**: SNMP counters (ifInOctets, ifOutOctets) are 32-bit or 64-bit unsigned integers that wrap around to zero. A 10 Gbps interface wraps a 32-bit counter every ~3.4 seconds. You need to detect and correct these wraps before computing throughput.
- **Counter resets**: Device reboots reset counters to zero mid-stream. These look like wraps but require different handling.
- **Collection gaps**: Agent restarts, network blips, and maintenance windows create gaps in your data. Generic `fillna()` doesn't know about your polling interval or seasonal patterns.
- **Metric-type-aware resampling**: You can't `mean()` a counter delta series or `sum()` a gauge. Resampling must respect whether the metric is a counter (sum/rate) or a gauge (mean/last).
- **Seasonal patterns**: Network traffic, CPU utilization, and disk I/O follow daily and weekly cycles. Understanding these patterns is essential for capacity planning and anomaly detection.

`inframetrics` handles all of these with a clean, chainable API.

## Installation

```bash
pip install inframetrics
```

Or install from source:

```bash
git clone https://github.com/cwccie/inframetrics.git
cd inframetrics
pip install -e ".[dev]"
```

## Quick Start

### Counter Unwrap + Rate Calculation

Convert raw SNMP counter values to throughput (bytes/sec):

```python
import pandas as pd
from inframetrics import CounterUnwrap, compute_rate

# Raw ifInOctets from SNMP polling (wraps at 2^32)
raw_counters = pd.Series(
    [4294967200, 4294967250, 50, 100, 150],
    index=pd.date_range("2026-01-01", periods=5, freq="1min"),
    name="ifInOctets",
)

# Unwrap the counter (auto-detects 32-bit vs 64-bit)
unwrapper = CounterUnwrap()
unwrapped = unwrapper.transform(raw_counters)
# Result: [4294967200, 4294967250, 4294967346, 4294967396, 4294967446]

# Compute bytes/sec rate
rate = compute_rate(raw_counters, bits=32)
# Result: per-second throughput with correct wrap handling

# Convert to bits/sec for display
bits_per_sec = rate * 8
```

### Pipeline API

Chain multiple transforms into a single reusable pipeline:

```python
from inframetrics import MetricsPipeline

# Build a pipeline for processing gauge metrics (e.g., CPU util)
pipeline = (
    MetricsPipeline(name="cpu_cleanup")
    .fill_gaps(method="linear", max_gap=10)
    .remove_outliers(detection="iqr", handling="clip")
    .resample("5min", metric_type="gauge")
)

# Apply to any pandas Series with a DatetimeIndex
clean_cpu = pipeline.run(raw_cpu_series)

# Also works on DataFrames (applies to each column)
clean_df = pipeline.run(multi_metric_dataframe)
```

### Counter Processing Pipeline

```python
pipeline = (
    MetricsPipeline(name="interface_traffic")
    .counter_unwrap(bits=32)
    .fill_gaps(method="linear")
    .resample("5min", metric_type="counter", agg="rate")
)

# Result: per-second throughput at 5-minute intervals
throughput = pipeline.run(raw_ifInOctets)
```

### Individual Transforms

Each transform is independently usable:

```python
from inframetrics import GapFiller, OutlierHandler, Resampler, SeasonalDecompose

# Fill gaps with seasonal interpolation
filler = GapFiller(method="seasonal", seasonal_period=1440)
filled = filler.transform(gappy_series)

# Detect and handle outliers
handler = OutlierHandler(detection="zscore", handling="interpolate", threshold=3.0)
cleaned = handler.transform(noisy_series)

# Resample with metric-type awareness
resampler = Resampler(target_interval="1h", metric_type="gauge", agg="mean")
hourly = resampler.transform(minute_series)

# Seasonal decomposition
decomp = SeasonalDecompose(season_type="daily")
result = decomp.transform(traffic_series)
print(result.trend, result.seasonal, result.residual)
```

### Aligning Multiple Series

```python
from inframetrics import align_series

# Align CPU, memory, and network metrics from different sources
aligned = align_series(
    [cpu_series, memory_series, network_series],
    method="outer",
    fill="linear",
    target_freq="1min",
)
```

### Export

```python
from inframetrics import to_csv, to_json

to_csv(processed_data, "output.csv")
to_json(processed_data, "output.json")
```

## CLI Usage

```bash
# Process a CSV file with counter unwrap and resampling
inframetrics process metrics.csv --unwrap --resample 5min --output clean.csv

# Fill gaps and remove outliers
inframetrics process cpu_data.csv --fill-gaps --remove-outliers -o cleaned.csv

# Specify column and output format
inframetrics process data.csv --column ifInOctets --unwrap --resample 1h -o result.json

# All transforms together
inframetrics process raw.csv --unwrap --fill-gaps --remove-outliers --resample 5min -o processed.csv
```

The input CSV should have a timestamp column (first column by default) and one or more numeric value columns.

## API Reference

### Core Classes

| Class | Description |
|-------|-------------|
| `MetricsPipeline` | Chainable preprocessing pipeline |
| `CounterUnwrap` | SNMP counter wrap detection and correction |
| `GapFiller` | Gap detection and filling (ffill, linear, seasonal) |
| `OutlierHandler` | Outlier detection and handling (IQR, Z-score) |
| `Resampler` | Metric-type-aware resampling |
| `SeasonalDecompose` | Trend/seasonal/residual decomposition |

### Functions

| Function | Description |
|----------|-------------|
| `compute_rate()` | Per-second rate from counter series |
| `align_series()` | Align multiple series to common timestamps |
| `to_csv()` / `to_json()` | Export processed data |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v --cov=inframetrics

# Lint
ruff check src/ tests/
```

## License

MIT License. Copyright (c) 2026 Corey Wade.
