---
name: eo-index
description: Remote sensing index calculation for vegetation, water body, building, snow/ice, fire, etc. || Calculate NDVI, NDWI, TVDI and other indices, results saved as .tif files
user-invocable: false
---

# Index Kit -- Remote Sensing Index Calculation

| Tool Name | Function | Required Input Bands | Output |
|-----------|----------|---------------------|--------|
| calculate_batch_ndvi | Batch calculate Normalized Difference Vegetation Index (NDVI) | NIR + Red | → str (path) |
| calculate_batch_ndwi | Batch calculate Normalized Difference Water Index (NDWI) | NIR + SWIR | → str (path) |
| calculate_batch_ndbi | Batch calculate Normalized Difference Built-up Index (NDBI) | SWIR + NIR | → str (path) |
| calculate_batch_evi | Batch calculate Enhanced Vegetation Index (EVI) | NIR + Red + Blue | → str (path) |
| calculate_batch_nbr | Batch calculate Normalized Burn Ratio (NBR) | NIR + SWIR | → str (path) |
| calculate_batch_fvc | Batch calculate Fractional Vegetation Cover (FVC) | NIR + Red | → str (path) |
| calculate_batch_wri | Batch calculate Water Ratio Index (WRI) | Green + Red + NIR + SWIR | → str (path) |
| calculate_batch_ndti | Batch calculate Normalized Difference Turbidity Index (NDTI) | Red + Green | → str (path) |
| calculate_batch_frp | Batch calculate Fire Radiative Power mask (FRP) | Thermal infrared | → str (path) |
| calculate_batch_ndsi | Batch calculate Normalized Difference Snow Index (NDSI) | Green + SWIR | → str (path) |
| calc_extreme_snow_loss_percentage_from_binary_map | Calculate extreme snow/ice loss area percentage from binary snow cover map | Binary map | → float |
| compute_tvdi | Calculate Temperature Vegetation Dryness Index (TVDI) based on NDVI-LST feature space trapezoid model, range 0 (wet) to 1 (dry) | NDVI raster + LST raster | → str (path) |

## Usage
1. Call `earth_agent.skill("index")` to view this document
2. Call `earth_agent.doc("index", "<tool_name>")` to view detailed parameters
3. Call `earth_agent.call("index", "<tool_name>", **kwargs)` to execute
