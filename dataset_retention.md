# ISPRS Dataset Retention Notes

Updated: 2026-04-11

This workspace is retained for the thesis task:
"Design and Implementation of a Deep Learning-Based Visible-Light Image Semantic Segmentation Algorithm".

The retention policy follows these rules:

- Keep data that directly supports 2D semantic segmentation training and reproduction.
- Keep RGB or optical image + mask pairs, processed train/val splits, and full-resolution label files.
- Remove DSM, 3D, LiDAR, and non-primary auxiliary data that is not needed for the current visible-light segmentation pipeline.

## Current retained directories

### Vaihingen

- `Vaihingen_data/03`
  - Ready-to-use patch split dataset.
  - Contains `train/images`, `train/labels`, `train/labels_color`, `val/images`, `val/labels`, `val/labels_color`.
- `Vaihingen_data/02`
  - Full-tile image/label pairs.
- `Vaihingen_data/示例数据`
  - Small example set for quick verification.
- `Vaihingen_data/Vaihingen/top`
  - Original optical tiles used for semantic labeling.
- `Vaihingen_data/Vaihingen/gts_for_participants`
  - Participant ground-truth labels.
- `Vaihingen_data/Vaihingen/top_mosaic_09cm_area*.tif`
  - Full-resolution ground-truth label files.
- `Vaihingen_data/Vaihingen/top_mosaic_09cm_area*_noBoundary.tif`
  - Eroded / no-boundary labels used by some evaluation and preprocessing pipelines.
- `Vaihingen_data/Vaihingen/Ortho`
  - Official orthomosaic kept as optional optical reference.

### Potsdam

- `Potsdam_data/03`
  - Ready-to-use patch split dataset.
  - Contains `train/images`, `train/labels`, `train/labels_color`, `val/images`, `val/labels`, `val/labels_color`.
- `Potsdam_data/02`
  - Full-tile RGB image/label pairs.
- `Potsdam_data/images`
  - Example RGB patches.
- `Potsdam_data/labels`
  - Example labels matching the example RGB patches.
- `Potsdam_data/01/Potsdam/2_Ortho_RGB`
  - Official RGB orthophotos. This is the primary retained Potsdam image source for visible-light experiments.
- `Potsdam_data/01/Potsdam/5_Labels_for_participants`
  - Participant label set.
- `Potsdam_data/01/Potsdam/5_Labels_for_participants_no_Boundary`
  - Participant no-boundary labels.
- `Potsdam_data/01/Potsdam/top_potsdam_*_label.tif`
  - Full-resolution labels.
- `Potsdam_data/01/Potsdam/top_potsdam_*_label_noBoundary.tif`
  - Full-resolution no-boundary labels.

## Removed directories

### Vaihingen

- `Vaihingen_data/Vaihingen/ALS`
- `Vaihingen_data/Vaihingen/DSM`
- `Vaihingen_data/Vaihingen/dsm`
- `Vaihingen_data/Vaihingen/3DLabeling`
- `Vaihingen_data/Vaihingen/Reference_3d_reconstruction`
- `Vaihingen_data/Vaihingen/Reference_object_detection`
- `Vaihingen_data/Vaihingen/Images`
- `Vaihingen_data/Vaihingen/dsm.vrt`
- `Vaihingen_data/Vaihingen/dsm_09cm_matching_area*.tfw`
- `Vaihingen_data/Vaihingen/dsm_09cm_matching_area*.tif`

### Potsdam

- `Potsdam_data/01/Potsdam/1_DSM`
- `Potsdam_data/01/Potsdam/1_DSM_normalisation`
- `Potsdam_data/01/Potsdam/3_Ortho_IRRG`
- `Potsdam_data/01/Potsdam/4_Ortho_RGBIR`
- `Potsdam_data/01/Potsdam/assess_classification_2D_ISPRS_web`

## Practical guidance

- For fastest reproduction with the current `GeoSeg` codebase, start from:
  - `Vaihingen_data/03`
  - `Potsdam_data/03`
- For rebuilding train/val splits or re-running patch generation later, use:
  - Vaihingen: `Vaihingen_data/Vaihingen/top` + `Vaihingen_data/Vaihingen/gts_for_participants` or full GT files
  - Potsdam: `Potsdam_data/01/Potsdam/2_Ortho_RGB` + label files under `Potsdam_data/01/Potsdam`
- For the thesis main line, prefer Potsdam RGB as the primary "visible-light" dataset.
- Vaihingen is still useful for benchmark reproduction, but its official TOP tiles are not strict RGB; they are commonly treated as optical benchmark inputs.
