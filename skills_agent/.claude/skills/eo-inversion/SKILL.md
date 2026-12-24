---
name: eo-inversion
description: Only for inverting physical quantities from raw bands (LST, water vapor, sea ice concentration, water turbidity, etc.) || Input raw bands, output physical quantity .tif files; not for statistical analysis
user-invocable: false
---

# Inversion Kit -- Geophysical Parameter Inversion

## LST Land Surface Temperature Series
| Tool Name | Function | Required Input Files | Output |
|-----------|----------|---------------------|--------|
| lst_single_channel | Single-channel method for land surface temperature inversion | Single thermal infrared band + RED band + NIR band | → str (path) |
| lst_multi_channel | Multi-channel method for land surface temperature inversion | Thermal infrared Band31 + Band32 (no emissivity file needed) | → str (path) |
| split_window | Split-window method for LST or PWV inversion | Band31 + Band32 + Emissivity Band31 + Emissivity Band32 | → str (path) |
| ttm_lst | Three-temperature method for land surface temperature inversion | Three thermal infrared bands | → str (path) |
| modis_day_night_lst | MODIS day/night brightness temperature for land surface temperature inversion | MODIS brightness temperature files (supports batch list) | → list[str] (paths) |
| temperature_emissivity_separation | TES algorithm for simultaneous temperature and emissivity inversion | Multiple thermal infrared bands | → str (path) |
| ATI | Apparent Thermal Inertia inversion | Daytime/nighttime thermal infrared + albedo | → str (path) |
| calculate_mean_lst_by_ndvi | Average LST within specified NDVI range | LST raster + NDVI raster + NDVI threshold | → float |
| calculate_max_lst_by_ndvi | Maximum LST within specified NDVI range | LST raster + NDVI raster + NDVI threshold | → float |

## Microwave Remote Sensing Series
| Tool Name | Function | Required Input Files | Output |
|-----------|----------|---------------------|--------|
| band_ratio | Band ratio method for precipitable water vapor (PWV) inversion | Multi-band brightness temperature files (supports batch list) | → list[str] (paths) |
| dual_polarization_differential | Dual-polarization differential parameter inversion | Dual-polarization microwave brightness temperature | → str (path) |
| dual_frequency_diff | Dual-frequency differential parameter inversion | Dual-frequency microwave brightness temperature | → str (path) |
| multi_freq_bt | Multi-frequency brightness temperature parameter inversion | Multi-frequency microwave brightness temperature | → str (path) |
| chang_single_param_inversion | Chang single-parameter microwave inversion | Single-frequency microwave brightness temperature | → str (path) |
| nasa_team_sea_ice_concentration | NASA Team algorithm for sea ice concentration inversion | Microwave brightness temperature (dual-polarization) | → str (path) |
| dual_polarization_ratio | Dual-polarization ratio parameter inversion | Dual-polarization microwave brightness temperature | → str (path) |
| calculate_water_turbidity_ntu | Optical method for water turbidity inversion (NTU) | Red band raster | → str (path) |

## Usage
1. Call `earth_agent.skill("inversion")` to view this document
2. Call `earth_agent.doc("inversion", "<tool_name>")` to view detailed parameters
3. Call `earth_agent.call("inversion", "<tool_name>", **kwargs)` to execute
