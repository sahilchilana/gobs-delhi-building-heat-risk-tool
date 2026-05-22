# Processed Data Files

The processed manuscript data files are distributed as GitHub Release assets,
not as normal git-tracked files.

Place these files in this directory before running the retained workflow:

- `Delhi_Building_Heat_Combined_Sequential.parquet`: intermediate Delhi feature
  table used by `scoring/HRI_Curated_scoring_notebook.ipynb`.
- `final_buildings_hri.parquet`: final building-level HRI table used by the
  manuscript table, figure, and Landsat thermal-agreement scripts.

The source Delhi building stock was downloaded from the GOBS dashboard. The
manuscript describes the environmental feature provenance and processing
workflow used to derive the processed tables retained here.
