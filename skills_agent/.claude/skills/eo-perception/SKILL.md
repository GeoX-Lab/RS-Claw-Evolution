---
name: eo-perception
description: Visual perception tasks including image segmentation, object detection, change detection, scene classification || Use when identifying targets or change areas in images
user-invocable: false
---

# Perception Kit -- Remote Sensing Image Perception

## Image Processing Tools
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| threshold_segmentation | Binary segmentation of raster by threshold | str path + float threshold | → str (path) |
| count_above_threshold | Count pixels exceeding threshold in raster | str path + float threshold | → int |
| count_skeleton_contours | Skeletonize image and count contours | str path | → int |
| bbox_expansion | Expand bounding box outward by specified radius | bbox + float radius | → bbox |
| bboxes2centroids | Convert bounding box list to centroid coordinate list | list[bbox] | → list[coordinates] |
| centroid_distance_extremes | Calculate nearest/farthest distances in centroid set | list[coordinates] | → dict(min, max) |
| calculate_bbox_area | Calculate total area of bounding box list | list[bbox] | → float |

## AI Model Tools
| Tool Name | Function | Input | Output |
|-----------|----------|-------|--------|
| MSCN | Remote sensing scene classification (land use/cover type) | str image path | → str (classification label + confidence JSON) |
| RemoteCLIP | CLIP-based remote sensing scene classification | str image path | → str (classification label) |
| Strip_R_CNN | Maritime/vessel object detection | str image path | → list[bbox] (bounding box list) |
| SM3Det | General remote sensing object detection | str image path | → list[bbox] (bounding box list) |
| RemoteSAM | Remote sensing image visual grounding and segmentation | str image path + text prompt | → grounding/segmentation result |
| InstructSAM | Instruction-guided object counting and segmentation | str image path + instruction | → int (count) |
| SAM2 | SAM2 instance segmentation, returns object bounding boxes | str image path | → list[bbox] |
| ChangeOS | Bi-temporal change detection, generates change area mask | str path × 2 (before/after) | → str (path) (change mask) |

> Note: `ChangeOS` is documented above but is **not registered** in this release -- its `@mcp.tool`
> decorator is commented out in `agent/tools/Perception.py`. Use it only after deploying a ChangeOS
> service and uncommenting that decorator.

## Usage
1. Call `earth_agent.skill("perception")` to view this document
2. Call `earth_agent.doc("perception", "<tool_name>")` to view detailed parameters
3. Call `earth_agent.call("perception", "<tool_name>", **kwargs)` to execute
