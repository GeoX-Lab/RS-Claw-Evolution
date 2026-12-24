---
name: eo-statistics
description: First choice for area/pixel percentage calculation; image statistics, math operations, temperature conversion, fire analysis || Use calculate_threshold_ratio for above-threshold pixel percentage; use calc_batch_image_mean for batch mean values
user-invocable: false
---

# Statistics Kit -- Image Statistics and Mathematical Operations

## Batch Image Statistics
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| calc_batch_image_mean | Batch calculate average pixel value for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_std | Batch calculate pixel standard deviation for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_median | Batch calculate median pixel value for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_min | Batch calculate minimum pixel value for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_max | Batch calculate maximum pixel value for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_skewness | Batch calculate pixel distribution skewness for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_kurtosis | Batch calculate pixel distribution kurtosis for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_sum | Batch calculate total pixel value sum for each raster file | list[str] file paths | → list[float] |
| calc_batch_image_hotspot_percentage | Batch calculate hotspot pixel percentage in each raster file | list[str] file paths + threshold | → list[float] |
| calc_batch_image_hotspot_tif | Batch generate binary hotspot mask rasters | list[str] file paths + threshold | → list[str] (paths) |
| calc_batch_image_mean_mean | Mean of means across multiple raster files (scalar) | list[str] file paths | → float |
| calc_batch_image_mean_max | Maximum value among means of multiple raster files | list[str] file paths | → float |
| calc_batch_image_mean_max_min | Mean, maximum, and minimum values of multiple raster files | list[str] file paths | → tuple(float, float, float) |
| calc_batch_image_mean_threshold | Batch calculate average percentage of pixels exceeding threshold | list[str] file paths + threshold | → float |

## Mathematical Operations
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| difference | Absolute difference between two values | float a, float b | → float |
| division | Divide two values | float a, float b | → float |
| multiply | Multiply two values | float a, float b | → float |
| subtract | Pixel-wise subtraction of two raster files and save | str path × 2 | → str (path) |
| percentage_change | Percentage change rate between two values ((b-a)/a×100) | float a, float b | → float |
| ceil_number | Round up to nearest integer | float | → int |
| mean | Mean of a numeric list | list[float] | → float |
| max_value_and_index | Maximum value and its index in a numeric list | list[float] | → dict |
| min_value_and_index | Minimum value and its index in a numeric list | list[float] | → dict |
| get_list_object_via_indexes | Get elements from list by indexes | list + list[int] | → list |

## Temperature Conversion
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| kelvin_to_celsius | Convert Kelvin temperature to Celsius | float | → float |
| celsius_to_kelvin | Convert Celsius temperature to Kelvin | float | → float |

## Fire Analysis
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| calc_batch_fire_pixels | Batch calculate fire pixel count in each raster file | list[str] file paths | → list[int] |
| create_fire_increase_map | Generate fire increase area mask raster | str path × 2 | → str (path) |
| identify_fire_prone_areas | Identify fire-prone areas and generate mask | list[str] file paths | → str (path) |
| get_percentile_value_from_image | Extract pixel value at specified percentile from raster file | str path + float percentile | → float |

## Area and Threshold
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| calculate_area | Calculate land cover area based on non-zero pixel count and spatial resolution | str path + float resolution | → float |
| calculate_threshold_ratio | Calculate percentage of pixels meeting threshold condition in single or multiple rasters (average) | str or list[str] + threshold | → float (percentage, e.g., 28.07) |
| calculate_multi_band_threshold_ratio | Percentage of pixels meeting conditions under multi-band joint conditions | str path + multi-band thresholds | → float |
| count_pixels_satisfying_conditions | Count total pixels satisfying multi-band conditions | str path + condition parameters | → int |
| count_images_exceeding_threshold_ratio | Count images where above-threshold pixel ratio exceeds specified value | list[str] + pixel threshold + ratio threshold | → int |
| average_ratio_exceeding_threshold | Calculate average of above-threshold pixel ratios across multiple rasters | list[str] + threshold | → float |
| count_images_exceeding_mean_multiplier | Count images where mean exceeds global mean multiplier | list[str] + multiplier | → int |
| calculate_band_mean_by_condition | When condition band meets threshold, calculate mean of target band | str path × 2 + threshold | → float |
| calc_threshold_value_mean | At pixel locations where path1 exceeds threshold, calculate mean of path2 | str path × 2 + threshold | → float |

## Aggregate Statistics
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| coefficient_of_variation | Coefficient of variation of a numeric list (CV = std/mean) | list[float] | → float |
| skewness | Skewness of a numeric list | list[float] | → float |
| kurtosis | Kurtosis of a numeric list | list[float] | → float |
| image_division_mean | Mean after pixel-wise division of two rasters | str path × 2 | → float |
| calculate_intersection_percentage | Intersection pixel percentage of two binary rasters | str path × 2 | → float |
| calculate_tif_average | Pixel-wise average of multiple raster files saved as new raster | list[str] + output path | → str (path) |
| calculate_tif_difference | Pixel-wise subtraction of two rasters saved as new raster | str path × 2 + output path | → str (path) |
| grayscale_to_colormap | Apply color mapping to grayscale raster and save | str path + colormap | → str (path) |

## File and Preprocessing
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| get_filelist | List complete paths of all files in directory | str directory path | → list[str] |
| radiometric_correction_sr | Landsat 8 surface reflectance radiometric correction | str path | → str (path) |
| apply_cloud_mask | Apply cloud/shadow mask to Landsat 8 imagery | str path × multiple | → str (path) |

## Usage
1. Call `earth_agent.skill("statistics")` to view this document
2. Call `earth_agent.doc("statistics", "<tool_name>")` to view detailed parameters
3. Call `earth_agent.call("statistics", "<tool_name>", **kwargs)` to execute
