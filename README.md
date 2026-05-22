# GOBS Building-Level Heat Risk Evaluation Package

This package contains the core retained code artifacts for the Building and
Environment manuscript on a building-level urban heat risk evaluation workflow
for Delhi.

## Repository contents

- `scoring/HRI_Curated_scoring_notebook.ipynb`: retained HRI scoring notebook
  used with the intermediate Delhi feature table.
- `manuscript_scripts/generate_gobs_tables_figures.py`: manuscript table and
  figure generation script.
- `manuscript_scripts/validate_hri_with_landsat_lst.py`: external Landsat
  thermal-agreement analysis used in the manuscript.
- `data/README.md`: names and roles of the processed Parquet files distributed
  with the manuscript release assets.

## Data files

The processed Parquet files are kept locally under `data/` while the package is
prepared. They are intentionally ignored by git because each file is too large
for a normal GitHub repository upload.

Attach these two files to the manuscript GitHub Release:

- `data/Delhi_Building_Heat_Combined_Sequential.parquet`: intermediate Delhi
  feature table used by the scoring notebook.
- `data/final_buildings_hri.parquet`: final building-level HRI table used by
  manuscript tables, figures, and the Landsat thermal-agreement script.

## Run the manuscript scripts

Create a Python environment and install the script dependencies:

```powershell
python -m pip install -r requirements.txt
```

Generate manuscript tables and figures from the final HRI Parquet:

```powershell
python manuscript_scripts/generate_gobs_tables_figures.py
```

Run the Landsat thermal-agreement analysis:

```powershell
python manuscript_scripts/validate_hri_with_landsat_lst.py
```

Generated files are written under `outputs/`. Figure 6 is generated only when
the optional dashboard screenshot is provided as `assets/dashboard_prototype.png`.

## GitHub publication workflow

1. Create a new public GitHub repository for this package.
2. Commit the code, notebook, README, requirements file, and `data/README.md`.
3. Create a GitHub Release for the manuscript version, for example
   `v1.0.0-manuscript`.
4. Upload the two Parquet files listed above as Release assets.
5. Record the public repository URL and the Release URL in the manuscript Data
   Availability and Code Availability statements.

## Feature provenance inventory

- Building stock: Delhi GOBS Version 1.0 building table retained for the
  5 January 2026 environmental feature-export run.
- Climate variables: daytime May 2023 ERA5-Land hourly summaries.
- NDVI: May 2023 Sentinel-2 Level-2A surface-reflectance median composite after
  filtering scenes to at most 10% cloud cover.
- Neighborhood perviousness: ESA WorldCover 10 m 2021 non-built pixels,
  aggregated with a circular four-pixel focal mean at the 30 m processing scale.
- Green-space distance term: GHSL P2023A zero built-surface open-area proxy with
  Google Earth Engine `fastDistanceTransform` at 30 m.
- Water distance: JRC Global Surface Water v1.4 occurrence greater than zero.
- Extraction: environmental layers sampled at building centroids with Google
  Earth Engine `sampleRegions` at 30 m export scale and exported in 44 chunks.
