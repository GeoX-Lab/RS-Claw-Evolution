---
name: eo-analysis
description: Time series analysis (trend, change points, seasonal decomposition, hotspot spatial analysis) || Input numeric sequences for trend/change point/seasonality analysis; input rasters for spatial hotspot analysis
user-invocable: false
---

# Analysis Kit -- Time Series and Spatial Analysis

All trend/decomposition/detection tools accept **numeric lists** (e.g., time series mean sequences) as input, not raster file paths.

## Trend Analysis
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| compute_linear_trend | Least squares linear trend fitting | y: list[float], x: list (optional) | → (slope, intercept), slope>0 means rising, slope<0 means falling |
| mann_kendall_test | Non-parametric Mann-Kendall trend significance test | y: list[float] | → (trend, p_value, ...) |
| sens_slope | Sen's slope estimator (robust to outliers) | y: list[float] | → float (slope) |

## Time Series Decomposition and Detection
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| stl_decompose | STL seasonal-trend decomposition, separates trend/seasonal/residual components | y: list[float], period: int | → dict(trend, seasonal, residual) |
| detect_change_points | PELT algorithm for detecting change point locations in time series | y: list[float] | → list[int] (change point indices) |
| autocorrelation_function | Calculate autocorrelation function (ACF) of time series | y: list[float], nlags: int | → list[float] |
| detect_seasonality_acf | Detect dominant seasonality period of time series based on ACF | y: list[float] | → int (period length) |
| count_spikes_from_values | Count number of rising spikes exceeding threshold in numeric sequence | values: list[float], threshold: float | → int |

## Spatial Hotspot Analysis
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| getis_ord_gi_star | Getis-Ord Gi* local spatial autocorrelation, generates hotspot significance raster | image_path: str | → str (path) |
| analyze_hotspot_direction | Analyze main spatial direction distribution of hotspot areas | hotspot_map_path: str | → dict (direction statistics) |

## Usage
1. Call `earth_agent.skill("analysis")` to view this document
2. Call `earth_agent.doc("analysis", "<tool_name>")` to view detailed parameters
3. Call `earth_agent.call("analysis", "<tool_name>", **kwargs)` to execute
