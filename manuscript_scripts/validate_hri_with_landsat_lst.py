from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
import shapely
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import from_bounds
from scipy.stats import spearmanr


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
HRI_PARQUET = PACKAGE_ROOT / "data" / "final_buildings_hri.parquet"
OUTPUT_DIR = PACKAGE_ROOT / "outputs" / "external_validation_landsat"
PLANETARY_COMPUTER_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
LANDSAT_SCENE_IDS = [
    "LC09_L2SP_147040_20230406_02_T1",
    "LC08_L2SP_146040_20230407_02_T1",
    "LC08_L2SP_147040_20230414_02_T1",
    "LC09_L2SP_146040_20230415_02_T1",
    "LC09_L2SP_147040_20230422_02_T1",
    "LC09_L2SP_147040_20230508_02_T1",
    "LC08_L2SP_146040_20230509_02_T1",
]
SCENE_PERIOD = "2023-04-06 to 2023-05-09"
SCENE_DESCRIPTION = (
    "quality-masked median composite of seven Landsat 8/9 Collection 2 "
    "Level-2 Surface Temperature scenes"
)

# Landsat Collection 2 Level-2 ST_B10 scale converts DN to kelvin.
ST_MULT = 0.00341802
ST_ADD_K = 149.0
KELVIN_TO_C = 273.15
QA_INVALID_BITS = sum(1 << bit for bit in [0, 1, 2, 3, 4])
GRID_SIZE_M = 1000
GRID_MIN_BUILDINGS = 30
CATEGORY_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def prepare_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def signed_landsat_items():
    catalog = Client.open(PLANETARY_COMPUTER_STAC)
    search = catalog.search(
        collections=["landsat-c2-l2"],
        ids=LANDSAT_SCENE_IDS,
        max_items=len(LANDSAT_SCENE_IDS),
    )
    items = {item.id: planetary_computer.sign(item) for item in search.items()}
    return [items[scene_id] for scene_id in LANDSAT_SCENE_IDS]


def read_building_centroids() -> pd.DataFrame:
    columns = [
        "building_id",
        "district_name",
        "HRI",
        "HRI_category",
        "thermal_demand",
        "vulnerability",
        "cooling_access",
        "geometry",
    ]
    df = pd.read_parquet(HRI_PARQUET, columns=columns)
    geoms = shapely.from_wkb(df.pop("geometry").to_numpy())
    centroids = shapely.centroid(geoms)
    df["lon"] = shapely.get_x(centroids)
    df["lat"] = shapely.get_y(centroids)
    return df


def extract_landsat_lst(
    df: pd.DataFrame,
    item,
    scene_index: int,
) -> tuple[pd.DataFrame, str]:
    st_href = item.assets["lwir11"].href
    qa_href = item.assets["qa_pixel"].href
    scene_column = f"landsat_lst_c_scene_{scene_index + 1}"
    scene_valid_column = f"landsat_valid_scene_{scene_index + 1}"
    with rasterio.open(st_href) as st_src, rasterio.open(qa_href) as qa_src:
        transformer = Transformer.from_crs("EPSG:4326", st_src.crs, always_xy=True)
        x, y = transformer.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
        if scene_index == 0:
            df["utm_x"] = x
            df["utm_y"] = y

        bounds = (
            float(np.nanmin(x) - 60),
            float(np.nanmin(y) - 60),
            float(np.nanmax(x) + 60),
            float(np.nanmax(y) + 60),
        )
        window = from_bounds(*bounds, transform=st_src.transform).round_offsets().round_lengths()
        st_dn = st_src.read(1, window=window, boundless=True, fill_value=0)
        qa = qa_src.read(1, window=window, boundless=True, fill_value=1)
        window_transform = st_src.window_transform(window)

        cols = np.floor((x - window_transform.c) / window_transform.a).astype(np.int64)
        rows = np.floor((y - window_transform.f) / window_transform.e).astype(np.int64)
        inside = (
            (rows >= 0)
            & (rows < st_dn.shape[0])
            & (cols >= 0)
            & (cols < st_dn.shape[1])
        )

        sampled_dn = np.zeros(len(df), dtype=np.uint16)
        sampled_qa = np.ones(len(df), dtype=np.uint16)
        sampled_dn[inside] = st_dn[rows[inside], cols[inside]]
        sampled_qa[inside] = qa[rows[inside], cols[inside]]

    valid = inside & (sampled_dn > 0) & ((sampled_qa & QA_INVALID_BITS) == 0)
    lst_c = np.full(len(df), np.nan, dtype=float)
    lst_c[valid] = sampled_dn[valid] * ST_MULT + ST_ADD_K - KELVIN_TO_C
    df[scene_column] = lst_c
    df[scene_valid_column] = valid
    return df, scene_column


def build_composite(df: pd.DataFrame, scene_columns: list[str]) -> pd.DataFrame:
    scene_values = df[scene_columns].to_numpy(dtype=float)
    df["landsat_valid_scene_count"] = np.sum(~np.isnan(scene_values), axis=1)
    with np.errstate(all="ignore"):
        df["landsat_lst_c"] = np.nanmedian(scene_values, axis=1)
    df["landsat_valid"] = df["landsat_valid_scene_count"] >= 3
    df.loc[~df["landsat_valid"], "landsat_lst_c"] = np.nan
    return df


def rho(x: pd.Series, y: pd.Series) -> float:
    return float(spearmanr(x, y, nan_policy="omit").statistic)


def metric_table(valid: pd.DataFrame) -> pd.DataFrame:
    hot_threshold = float(valid["landsat_lst_c"].quantile(0.90))
    critical = valid["HRI_category"] == "CRITICAL"
    hot = valid["landsat_lst_c"] >= hot_threshold
    metrics = [
        ("valid_building_samples", int(len(valid))),
        ("landsat_scene_period", SCENE_PERIOD),
        (
            "median_valid_landsat_scenes_per_building",
            float(valid["landsat_valid_scene_count"].median()),
        ),
        ("landsat_lst_c_median", float(valid["landsat_lst_c"].median())),
        ("landsat_lst_c_p90", hot_threshold),
        ("spearman_hri_vs_lst", rho(valid["HRI"], valid["landsat_lst_c"])),
        (
            "spearman_thermal_demand_vs_lst",
            rho(valid["thermal_demand"], valid["landsat_lst_c"]),
        ),
        (
            "spearman_cooling_access_vs_lst",
            rho(valid["cooling_access"], valid["landsat_lst_c"]),
        ),
        (
            "critical_mean_lst_c",
            float(valid.loc[critical, "landsat_lst_c"].mean()),
        ),
        (
            "noncritical_mean_lst_c",
            float(valid.loc[~critical, "landsat_lst_c"].mean()),
        ),
        (
            "critical_minus_noncritical_mean_lst_c",
            float(
                valid.loc[critical, "landsat_lst_c"].mean()
                - valid.loc[~critical, "landsat_lst_c"].mean()
            ),
        ),
        (
            "critical_share_in_hottest_lst_decile",
            float(critical[hot].mean()),
        ),
        (
            "hottest_lst_decile_share_that_is_critical",
            float(hot[critical].mean()),
        ),
        (
            "top_decile_overlap_hri_and_lst",
            float((critical & hot).sum() / critical.sum()),
        ),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def category_summary(valid: pd.DataFrame) -> pd.DataFrame:
    summary = (
        valid.groupby("HRI_category", observed=False)
        .agg(
            buildings=("HRI", "size"),
            mean_hri=("HRI", "mean"),
            median_hri=("HRI", "median"),
            mean_thermal_demand=("thermal_demand", "mean"),
            mean_landsat_lst_c=("landsat_lst_c", "mean"),
            median_landsat_lst_c=("landsat_lst_c", "median"),
            p25_landsat_lst_c=("landsat_lst_c", lambda s: s.quantile(0.25)),
            p75_landsat_lst_c=("landsat_lst_c", lambda s: s.quantile(0.75)),
        )
        .reindex(CATEGORY_ORDER)
        .reset_index()
    )
    return summary


def district_summary(valid: pd.DataFrame) -> pd.DataFrame:
    summary = (
        valid.groupby("district_name")
        .agg(
            buildings=("HRI", "size"),
            mean_hri=("HRI", "mean"),
            mean_thermal_demand=("thermal_demand", "mean"),
            mean_cooling_access=("cooling_access", "mean"),
            mean_landsat_lst_c=("landsat_lst_c", "mean"),
            median_landsat_lst_c=("landsat_lst_c", "median"),
        )
        .sort_values("mean_landsat_lst_c", ascending=False)
        .reset_index()
    )
    return summary


def grid_summary(valid: pd.DataFrame) -> pd.DataFrame:
    with_grid = valid.copy()
    with_grid["grid_x"] = np.floor(with_grid["utm_x"] / GRID_SIZE_M).astype(int)
    with_grid["grid_y"] = np.floor(with_grid["utm_y"] / GRID_SIZE_M).astype(int)
    summary = (
        with_grid.groupby(["grid_x", "grid_y"])
        .agg(
            buildings=("HRI", "size"),
            mean_hri=("HRI", "mean"),
            mean_thermal_demand=("thermal_demand", "mean"),
            mean_cooling_access=("cooling_access", "mean"),
            mean_landsat_lst_c=("landsat_lst_c", "mean"),
        )
        .query("buildings >= @GRID_MIN_BUILDINGS")
        .reset_index()
    )
    summary["grid_center_x"] = (summary["grid_x"] + 0.5) * GRID_SIZE_M
    summary["grid_center_y"] = (summary["grid_y"] + 0.5) * GRID_SIZE_M
    return summary


def aggregated_metrics(grid: pd.DataFrame, district: pd.DataFrame) -> pd.DataFrame:
    rows = [
        (
            "grid_cells_ge_30_buildings",
            int(len(grid)),
        ),
        (
            "spearman_grid_mean_hri_vs_mean_lst",
            rho(grid["mean_hri"], grid["mean_landsat_lst_c"]),
        ),
        (
            "spearman_grid_mean_thermal_demand_vs_mean_lst",
            rho(grid["mean_thermal_demand"], grid["mean_landsat_lst_c"]),
        ),
        (
            "districts",
            int(len(district)),
        ),
        (
            "spearman_district_mean_hri_vs_mean_lst",
            rho(district["mean_hri"], district["mean_landsat_lst_c"]),
        ),
        (
            "spearman_district_mean_thermal_demand_vs_mean_lst",
            rho(
                district["mean_thermal_demand"],
                district["mean_landsat_lst_c"],
            ),
        ),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def per_scene_metrics(
    samples: pd.DataFrame,
    items: list,
    scene_columns: list[str],
) -> pd.DataFrame:
    rows = []
    for item, scene_column in zip(items, scene_columns):
        scene_valid = samples.loc[samples[scene_column].notna()].copy()
        rows.append(
            {
                "planetary_computer_item_id": item.id,
                "scene_date": item.datetime.date().isoformat(),
                "platform": item.properties.get("platform"),
                "scene_cloud_cover_pct": item.properties.get("eo:cloud_cover"),
                "valid_building_samples": int(len(scene_valid)),
                "median_landsat_lst_c": float(scene_valid[scene_column].median()),
                "spearman_hri_vs_lst": rho(scene_valid["HRI"], scene_valid[scene_column]),
                "spearman_thermal_demand_vs_lst": rho(
                    scene_valid["thermal_demand"],
                    scene_valid[scene_column],
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_category_figure(valid: pd.DataFrame, category: pd.DataFrame) -> None:
    rng = np.random.default_rng(20260522)
    samples = []
    for label in CATEGORY_ORDER:
        values = valid.loc[valid["HRI_category"] == label, "landsat_lst_c"].to_numpy()
        if len(values) > 5000:
            values = rng.choice(values, size=5000, replace=False)
        samples.append(values)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    violin = axes[0].violinplot(samples, showmeans=True, showmedians=True)
    for body in violin["bodies"]:
        body.set_facecolor("#5f6c8a")
        body.set_alpha(0.55)
        body.set_edgecolor("#1c2333")
    axes[0].set_xticks(range(1, len(CATEGORY_ORDER) + 1), CATEGORY_ORDER)
    axes[0].set_ylabel("Landsat surface temperature (deg C)")
    axes[0].set_title("Landsat thermal benchmark by HRI priority class")
    axes[0].grid(axis="y", color="#d7dbe3", linewidth=0.7)

    x = np.arange(len(CATEGORY_ORDER))
    axes[1].bar(
        x,
        category["mean_landsat_lst_c"],
        color=["#6c8ebf", "#f0b35a", "#d96b5a", "#a84040"],
        width=0.68,
    )
    axes[1].set_xticks(x, CATEGORY_ORDER)
    axes[1].set_ylabel("Mean Landsat surface temperature (deg C)")
    axes[1].set_title("Category mean thermal benchmark")
    axes[1].grid(axis="y", color="#d7dbe3", linewidth=0.7)
    for index, value in enumerate(category["mean_landsat_lst_c"]):
        axes[1].text(index, value + 0.08, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("External thermal agreement check using pre-monsoon Landsat ST", fontsize=12)
    fig.savefig(OUTPUT_DIR / "Figure_Landsat_external_thermal_check.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "Figure_Landsat_external_thermal_check.pdf")
    plt.close(fig)


def write_summary(
    all_samples: pd.DataFrame,
    valid: pd.DataFrame,
    metrics: pd.DataFrame,
    category: pd.DataFrame,
    district: pd.DataFrame,
    grid: pd.DataFrame,
    aggregate: pd.DataFrame,
    items: list,
    scene_metrics: pd.DataFrame,
) -> None:
    metric_lookup = dict(zip(metrics["metric"], metrics["value"]))
    agg_lookup = dict(zip(aggregate["metric"], aggregate["value"]))
    lines = [
        "# Landsat External Thermal Check",
        "",
        f"- Validation product: {SCENE_DESCRIPTION}",
        f"- Landsat scene period: {SCENE_PERIOD}",
        f"- Planetary Computer item ids used for raster access: {', '.join(f'`{item.id}`' for item in items)}",
        f"- Scene cloud cover metadata range: {float(scene_metrics['scene_cloud_cover_pct'].min()):.2f}% to {float(scene_metrics['scene_cloud_cover_pct'].max()):.2f}%",
        f"- Building records sampled: {len(all_samples):,}",
        f"- Buildings with at least three valid quality-masked Landsat samples: {len(valid):,}",
        "",
        "## Comparison Design",
        "",
        "Building centroids from the final HRI parquet were sampled against Landsat Collection 2 Level-2 ST_B10 scenes. "
        "The QA_PIXEL mask removes fill, dilated-cloud, cirrus, cloud, and cloud-shadow bits before the ST_B10 digital numbers "
        "are converted to degrees Celsius with the Landsat Collection 2 surface-temperature scale factor. "
        "The independent thermal benchmark is the per-building median across valid pre-monsoon scene samples.",
        "",
        "## Key Metrics",
        "",
        f"- Building-level Spearman rho, HRI versus Landsat ST: {float(metric_lookup['spearman_hri_vs_lst']):.3f}",
        f"- Building-level Spearman rho, thermal demand versus Landsat ST: {float(metric_lookup['spearman_thermal_demand_vs_lst']):.3f}",
        f"- Critical-minus-noncritical mean Landsat ST: {float(metric_lookup['critical_minus_noncritical_mean_lst_c']):.2f} deg C",
        f"- Grid-level Spearman rho, mean HRI versus mean Landsat ST over {int(agg_lookup['grid_cells_ge_30_buildings']):,} 1 km cells: {float(agg_lookup['spearman_grid_mean_hri_vs_mean_lst']):.3f}",
        f"- Grid-level Spearman rho, mean thermal demand versus mean Landsat ST: {float(agg_lookup['spearman_grid_mean_thermal_demand_vs_mean_lst']):.3f}",
        f"- District-level Spearman rho, mean HRI versus mean Landsat ST over {int(agg_lookup['districts'])} districts: {float(agg_lookup['spearman_district_mean_hri_vs_mean_lst']):.3f}",
        "",
        "## Interpretation Boundary",
        "",
        "This analysis supplies an independent surface-temperature benchmark for the screening workflow. "
        "It does not replace indoor-temperature monitoring, outdoor thermal-comfort observations, building-energy data, "
        "or heat-health outcome validation.",
        "",
    ]
    (OUTPUT_DIR / "landsat_external_validation_summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    prepare_output_dir()
    items = signed_landsat_items()
    samples = read_building_centroids()
    scene_columns = []
    for scene_index, item in enumerate(items):
        samples, scene_column = extract_landsat_lst(samples, item, scene_index)
        scene_columns.append(scene_column)
    samples = build_composite(samples, scene_columns)
    valid = samples.loc[samples["landsat_valid"]].copy()
    valid["HRI_category"] = pd.Categorical(
        valid["HRI_category"],
        categories=CATEGORY_ORDER,
        ordered=True,
    )

    metrics = metric_table(valid)
    category = category_summary(valid)
    district = district_summary(valid)
    grid = grid_summary(valid)
    aggregate = aggregated_metrics(grid, district)
    scenes = per_scene_metrics(samples, items, scene_columns)

    samples.to_parquet(OUTPUT_DIR / "landsat_building_samples.parquet", index=False)
    metrics.to_csv(OUTPUT_DIR / "landsat_building_metrics.csv", index=False)
    aggregate.to_csv(OUTPUT_DIR / "landsat_aggregated_metrics.csv", index=False)
    scenes.to_csv(OUTPUT_DIR / "landsat_scene_metrics.csv", index=False)
    category.to_csv(OUTPUT_DIR / "landsat_hri_category_summary.csv", index=False)
    district.to_csv(OUTPUT_DIR / "landsat_district_summary.csv", index=False)
    grid.to_csv(OUTPUT_DIR / "landsat_grid_1km_summary.csv", index=False)
    (OUTPUT_DIR / "planetary_computer_landsat_items.json").write_text(
        json.dumps([item.to_dict() for item in items], indent=2),
        encoding="utf-8",
    )
    plot_category_figure(valid, category)
    write_summary(samples, valid, metrics, category, district, grid, aggregate, items, scenes)

    print(metrics.to_string(index=False))
    print()
    print(aggregate.to_string(index=False))
    print()
    print(scenes.to_string(index=False))
    print()
    print(category.to_string(index=False))
    print(f"\nWrote outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
