from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageOps


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PACKAGE_ROOT / "data" / "final_buildings_hri.parquet"
OUTPUT_DIR = PACKAGE_ROOT / "outputs" / "manuscript_artifacts"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
DASHBOARD_SCREENSHOT = PACKAGE_ROOT / "assets" / "dashboard_prototype.png"


CATEGORY_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
CATEGORY_COLORS = {
    "LOW": "#2a9d8f",
    "MEDIUM": "#e9c46a",
    "HIGH": "#f4a261",
    "CRITICAL": "#c1121f",
}

DISTRICT_LABELS = {
    "central delhi": "Central Delhi",
    "east delhi": "East Delhi",
    "new delhi": "New Delhi",
    "north delhi": "North Delhi",
    "north east delhi": "North East Delhi",
    "north west delhi": "North West Delhi",
    "shahdara": "Shahdara",
    "south delhi": "South Delhi",
    "south east delhi": "South East Delhi",
    "south west delhi": "South West Delhi",
    "west delhi": "West Delhi",
}


def ensure_dirs() -> None:
    for path in [FIG_DIR, TABLE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def clean_district(value: str) -> str:
    return DISTRICT_LABELS.get(str(value).strip().lower(), str(value).strip().title())


def wkb_centroid_bounds(wkb: bytes) -> tuple[float, float, float, float, float, float]:
    """Return lon, lat centroid and bounds for little-endian WKB Polygon/MultiPolygon."""

    def read_polygon(buf: bytes, pos: int) -> tuple[list[tuple[float, float]], int]:
        rings, = struct.unpack_from("<I", buf, pos)
        pos += 4
        points: list[tuple[float, float]] = []
        for ring_index in range(rings):
            n_points, = struct.unpack_from("<I", buf, pos)
            pos += 4
            ring = []
            for _ in range(n_points):
                x, y = struct.unpack_from("<dd", buf, pos)
                pos += 16
                ring.append((x, y))
            if ring_index == 0:
                points.extend(ring)
        return points, pos

    if not wkb:
        return (math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    endian = wkb[0]
    if endian != 1:
        raise ValueError("Only little-endian WKB is supported by this lightweight parser.")
    geom_type, = struct.unpack_from("<I", wkb, 1)
    pos = 5
    points: list[tuple[float, float]] = []
    if geom_type == 3:
        points, _ = read_polygon(wkb, pos)
    elif geom_type == 6:
        n_polys, = struct.unpack_from("<I", wkb, pos)
        pos += 4
        for _ in range(n_polys):
            if wkb[pos] != 1:
                raise ValueError("Only little-endian WKB multipolygon parts are supported.")
            sub_type, = struct.unpack_from("<I", wkb, pos + 1)
            if sub_type != 3:
                raise ValueError(f"Unexpected sub-geometry type {sub_type}.")
            sub_points, pos = read_polygon(wkb, pos + 5)
            points.extend(sub_points)
    else:
        raise ValueError(f"Unsupported WKB geometry type {geom_type}.")
    if not points:
        return (math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    xs = np.array([p[0] for p in points], dtype="float64")
    ys = np.array([p[1] for p in points], dtype="float64")
    return float(xs.mean()), float(ys.mean()), float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def load_data() -> pd.DataFrame:
    cols = [
        "building_id",
        "district_name",
        "HRI",
        "HRI_category",
        "thermal_demand",
        "vulnerability",
        "cooling_access",
        "building_height",
        "building_floor",
        "area_in_meters",
        "landuse",
        "NDVI",
        "dist_green_m",
        "dist_water_m",
        "geometry",
    ]
    df = pd.read_parquet(DATA_PATH, columns=cols)
    df["district"] = df["district_name"].map(clean_district)
    df["HRI_category"] = df["HRI_category"].astype(str).str.upper()
    return df


def add_centroids(df: pd.DataFrame) -> pd.DataFrame:
    values = np.array([wkb_centroid_bounds(g) for g in df["geometry"].values], dtype="float64")
    df = df.copy()
    df["lon"] = values[:, 0]
    df["lat"] = values[:, 1]
    df["min_lon"] = values[:, 2]
    df["min_lat"] = values[:, 3]
    df["max_lon"] = values[:, 4]
    df["max_lat"] = values[:, 5]
    return df


def fmt_int(x: float | int) -> str:
    return f"{int(round(x)):,}"


def fmt_float(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def pct(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}%"


def save_table(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(TABLE_DIR / f"{filename}.csv", index=False)


def markdown_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, disable_numparse=True)


def build_tables(df: pd.DataFrame) -> str:
    n = len(df)

    table1 = pd.DataFrame(
        [
            ["building_id", "Identifier", "Record key", "Unique building identifier"],
            ["district_name", "Administrative unit", "Aggregation", "District assignment for summaries"],
            ["geometry", "Building footprint", "Spatial unit", "WKB polygon geometry"],
            ["building_height", "Morphology", "Thermal demand / interpretation", "Estimated building height"],
            ["building_floor", "Morphology", "Thermal demand / interpretation", "Estimated number of floors"],
            ["area_in_meters", "Morphology", "Thermal demand / interpretation", "Building footprint area"],
            ["landuse", "Land use", "Vulnerability / interpretation", "Broad occupancy and activity category"],
            ["NDVI", "Vegetation", "Cooling access / interpretation", "Local greenness proxy"],
            ["dist_green_m", "Green proximity", "Cooling access / interpretation", "Distance to green space"],
            ["dist_water_m", "Water proximity", "Cooling access / interpretation", "Distance to water"],
            ["thermal_demand", "Component score", "HRI input", "Normalized heat-demand score"],
            ["vulnerability", "Component score", "HRI input", "Normalized vulnerability score"],
            ["cooling_access", "Component score", "HRI risk-reducing input", "Normalized cooling-resource score"],
            ["HRI", "Output", "Final score", "thermal_demand x vulnerability x (1 - cooling_access)"],
            ["HRI_category", "Output", "Priority class", "LOW, MEDIUM, HIGH, or CRITICAL"],
        ],
        columns=["Variable", "Type", "Role in workflow", "Interpretation"],
    )
    save_table(table1, "Table_1_input_variables")

    q40, q70, q90 = df["HRI"].quantile([0.4, 0.7, 0.9]).values
    counts = df["HRI_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0).astype(int)
    thresholds = [
        f"HRI < {q40:.6f}",
        f"{q40:.6f} <= HRI < {q70:.6f}",
        f"{q70:.6f} <= HRI < {q90:.6f}",
        f"HRI >= {q90:.6f}",
    ]
    bands = ["Bottom 40%", "40th-70th percentile", "70th-90th percentile", "Top 10%"]
    table2 = pd.DataFrame(
        {
            "Category": CATEGORY_ORDER,
            "Percentile band": bands,
            "HRI threshold": thresholds,
            "Buildings": [fmt_int(v) for v in counts.values],
            "Share": [pct(v / n * 100, 1) for v in counts.values],
        }
    )
    save_table(table2, "Table_2_hri_categories")

    district = (
        df.groupby("district")
        .agg(
            Buildings=("HRI", "size"),
            Mean_HRI=("HRI", "mean"),
            Mean_thermal_demand=("thermal_demand", "mean"),
            Mean_vulnerability=("vulnerability", "mean"),
            Mean_cooling_access=("cooling_access", "mean"),
            Critical=("HRI_category", lambda s: int((s == "CRITICAL").sum())),
        )
        .reset_index()
    )
    district["Critical_share_value"] = district["Critical"] / district["Buildings"] * 100
    district = district.sort_values(["Mean_HRI", "Critical"], ascending=False)
    table3 = pd.DataFrame(
        {
            "District": district["district"],
            "Buildings": district["Buildings"].map(fmt_int),
            "Mean HRI": district["Mean_HRI"].map(lambda x: fmt_float(x, 3)),
            "CRITICAL buildings": district["Critical"].map(fmt_int),
            "CRITICAL share": district["Critical_share_value"].map(lambda x: pct(x, 2)),
            "Mean thermal demand": district["Mean_thermal_demand"].map(lambda x: fmt_float(x, 3)),
            "Mean vulnerability": district["Mean_vulnerability"].map(lambda x: fmt_float(x, 3)),
            "Mean cooling access": district["Mean_cooling_access"].map(lambda x: fmt_float(x, 3)),
        }
    )
    save_table(table3, "Table_3_district_summary")

    crit_mask = df["HRI_category"] == "CRITICAL"
    variables = [
        ("thermal_demand", "Thermal demand"),
        ("vulnerability", "Vulnerability"),
        ("cooling_access", "Cooling access"),
        ("building_height", "Building height (m)"),
        ("building_floor", "Floors"),
        ("area_in_meters", "Footprint area (m2)"),
        ("NDVI", "NDVI"),
        ("dist_green_m", "Distance to green space (m)"),
        ("dist_water_m", "Distance to water (m)"),
    ]
    rows = []
    for col, label in variables:
        c = df.loc[crit_mask, col].mean()
        nc = df.loc[~crit_mask, col].mean()
        rel = (c - nc) / nc * 100 if nc else math.nan
        rows.append([label, fmt_float(c, 3), fmt_float(nc, 3), pct(rel, 1)])
    table4 = pd.DataFrame(rows, columns=["Variable", "CRITICAL mean", "Noncritical mean", "Relative difference"])
    save_table(table4, "Table_4_critical_vs_noncritical")

    land = (
        df.groupby("landuse")
        .agg(
            Buildings=("HRI", "size"),
            Mean_HRI=("HRI", "mean"),
            Critical=("HRI_category", lambda s: int((s == "CRITICAL").sum())),
        )
        .reset_index()
    )
    total_critical = int(crit_mask.sum())
    land["Critical_share_city"] = land["Critical"] / total_critical * 100
    land["Critical_share_landuse"] = land["Critical"] / land["Buildings"] * 100
    land = land.sort_values(["Critical", "Mean_HRI"], ascending=False)
    table5 = pd.DataFrame(
        {
            "Land use": land["landuse"],
            "Buildings": land["Buildings"].map(fmt_int),
            "Mean HRI": land["Mean_HRI"].map(lambda x: fmt_float(x, 3)),
            "CRITICAL buildings": land["Critical"].map(fmt_int),
            "Share of CRITICAL class": land["Critical_share_city"].map(lambda x: pct(x, 2)),
            "Within-land-use CRITICAL share": land["Critical_share_landuse"].map(lambda x: pct(x, 2)),
        }
    )
    save_table(table5, "Table_5_landuse_summary")

    sections = [
        ("Table 1. Building, environmental, component, and output variables used in the final analytical dataset.", table1),
        ("Table 2. City-relative HRI categories used for prioritization in the Delhi building stock.", table2),
        ("Table 3. District-level Heat Risk Index summaries and CRITICAL-building burden across Delhi.", table3),
        ("Table 4. Component, environmental, and morphology differences between CRITICAL and noncritical buildings.", table4),
        ("Table 5. Land-use composition of the Delhi building stock and contribution to the citywide CRITICAL class.", table5),
    ]
    md = ["# GOBS Manuscript Tables", ""]
    for caption, table in sections:
        md.append(f"## {caption}")
        md.append("")
        md.append(markdown_table(table))
        md.append("")
    return "\n".join(md)


def set_common_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
        }
    )


def savefig(fig: plt.Figure, stem: str) -> None:
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, bbox_inches="tight", dpi=300)
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


def figure1_study_area(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    hb = ax.hexbin(df["lon"], df["lat"], gridsize=150, bins="log", mincnt=1, cmap="viridis", linewidths=0)
    cb = fig.colorbar(hb, ax=ax, shrink=0.78, pad=0.02)
    cb.set_label("Building density (log count)")
    centers = df.groupby("district")[["lon", "lat"]].median().reset_index()
    for _, row in centers.iterrows():
        ax.text(
            row["lon"],
            row["lat"],
            row["district"].replace(" Delhi", ""),
            ha="center",
            va="center",
            fontsize=6.6,
            color="#111827",
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", boxstyle="round,pad=0.18", alpha=0.8),
        )
    ax.set_title("Delhi building-level analytical coverage")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    savefig(fig, "Figure_1_study_area_building_coverage")


def draw_box(ax, xy, wh, title, lines, color):
    x, y = xy
    w, h = wh
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.4,
        edgecolor=color,
        facecolor="#ffffff",
    )
    ax.add_patch(box)
    ax.text(x + 0.03, y + h - 0.08, title, fontsize=10, fontweight="bold", color=color, va="top")
    for i, line in enumerate(lines):
        ax.text(x + 0.03, y + h - 0.16 - 0.07 * i, line, fontsize=8.5, color="#1f2937", va="top")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color="#475569"))


def figure2_workflow() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.93, "Building-level urban heat risk evaluation workflow", ha="center", fontsize=12.5, fontweight="bold")

    def box(x, y, w, h, title, lines, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            linewidth=1.5,
            edgecolor=color,
            facecolor="#ffffff",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.065, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=color)
        for i, line in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.125 - 0.045 * i, line, ha="center", va="top", fontsize=8.2, color="#1f2937")

    box(
        0.04,
        0.34,
        0.22,
        0.34,
        "Open inputs",
        ["GOBS building stock", "Morphology and land use", "NDVI, green space, water"],
        "#0f766e",
    )
    box(0.36, 0.68, 0.20, 0.17, "Thermal demand", [], "#b45309")
    box(0.36, 0.43, 0.20, 0.17, "Vulnerability", [], "#7c3aed")
    box(0.36, 0.18, 0.20, 0.17, "Cooling access", [], "#15803d")
    box(0.64, 0.39, 0.18, 0.25, "Heat Risk Index", ["Demand x vulnerability", "x (1 - cooling access)"], "#be123c")
    box(0.86, 0.33, 0.12, 0.36, "Audit + outputs", ["Formula checks", "Maps and tables", "Ranked buildings", "Dashboard advisory"], "#0f172a")
    for y in [0.765, 0.515, 0.265]:
        arrow(ax, (0.26, 0.51), (0.36, y))
    for y in [0.765, 0.515, 0.265]:
        arrow(ax, (0.56, y), (0.64, 0.515))
    arrow(ax, (0.82, 0.515), (0.86, 0.515))
    savefig(fig, "Figure_2_tool_architecture")


def figure3_distribution(df: pd.DataFrame) -> None:
    q40, q70, q90 = df["HRI"].quantile([0.4, 0.7, 0.9]).values
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.hist(df["HRI"], bins=120, color="#6b7280", alpha=0.82, edgecolor="none")
    for value, label, color in [
        (q40, "40th percentile", CATEGORY_COLORS["LOW"]),
        (q70, "70th percentile", CATEGORY_COLORS["HIGH"]),
        (q90, "90th percentile", CATEGORY_COLORS["CRITICAL"]),
    ]:
        ax.axvline(value, color=color, linewidth=2.0)
        ax.text(value, ax.get_ylim()[1] * 0.92, f"{label}\n{value:.3f}", rotation=90, va="top", ha="right", color=color)
    ax.set_title("Citywide building-level HRI distribution")
    ax.set_xlabel("Heat Risk Index")
    ax.set_ylabel("Number of buildings")
    ax.ticklabel_format(axis="y", style="plain")
    savefig(fig, "Figure_3_hri_distribution_thresholds")


def figure4_spatial_patterns(df: pd.DataFrame) -> None:
    district = (
        df.groupby("district")
        .agg(mean_hri=("HRI", "mean"), buildings=("HRI", "size"), critical=("HRI_category", lambda s: int((s == "CRITICAL").sum())))
        .reset_index()
    )
    district["critical_share"] = district["critical"] / district["buildings"] * 100
    district = district.sort_values("mean_hri", ascending=True)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(df.index.values, size=min(180_000, len(df)), replace=False)
    sample = df.loc[sample_idx]
    crit = df[df["HRI_category"] == "CRITICAL"]
    fig = plt.figure(figsize=(10.8, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.95, 1.15], hspace=0.32, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[0, 1])
    ax4 = fig.add_subplot(gs[1, 1])
    ax1.barh(district["district"], district["mean_hri"], color="#ef4444")
    ax1.set_xlabel("Mean HRI")
    ax1.set_title("District mean HRI")
    ax2.barh(district["district"], district["critical_share"], color="#b91c1c")
    ax2.set_xlabel("CRITICAL share (%)")
    ax2.set_title("District share in top-decile risk class")
    sc = ax3.scatter(sample["lon"], sample["lat"], c=sample["HRI"], s=0.35, cmap="inferno", alpha=0.55, linewidths=0)
    ax3.set_title("Sampled building-level HRI")
    ax3.set_xlabel("Longitude")
    ax3.set_ylabel("Latitude")
    ax3.set_aspect("equal", adjustable="box")
    fig.colorbar(sc, ax=ax3, fraction=0.046, pad=0.02, label="HRI")
    hb = ax4.hexbin(crit["lon"], crit["lat"], gridsize=120, bins="log", mincnt=1, cmap="Reds", linewidths=0)
    ax4.set_title("CRITICAL building density")
    ax4.set_xlabel("Longitude")
    ax4.set_ylabel("Latitude")
    ax4.set_aspect("equal", adjustable="box")
    fig.colorbar(hb, ax=ax4, fraction=0.046, pad=0.02, label="Log count")
    savefig(fig, "Figure_4_spatial_risk_patterns")


def figure5_component_profiles(df: pd.DataFrame) -> None:
    corr_vars = [
        ("cooling_access", "Cooling access"),
        ("vulnerability", "Vulnerability"),
        ("thermal_demand", "Thermal demand"),
        ("building_height", "Height"),
        ("building_floor", "Floors"),
        ("NDVI", "NDVI"),
        ("area_in_meters", "Area"),
        ("dist_green_m", "Distance to green"),
        ("dist_water_m", "Distance to water"),
    ]
    corr = pd.Series({label: df["HRI"].corr(df[col]) for col, label in corr_vars}).sort_values()
    crit = df["HRI_category"] == "CRITICAL"
    profile_vars = [
        ("thermal_demand", "Thermal demand"),
        ("vulnerability", "Vulnerability"),
        ("cooling_access", "Cooling access"),
        ("NDVI", "NDVI"),
        ("building_height", "Height"),
        ("building_floor", "Floors"),
        ("area_in_meters", "Area"),
    ]
    profile = []
    for col, label in profile_vars:
        c = df.loc[crit, col].mean()
        nc = df.loc[~crit, col].mean()
        profile.append((label, (c - nc) / nc * 100))
    prof = pd.Series(dict(profile)).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    colors = ["#0f766e" if v < 0 else "#b91c1c" for v in corr.values]
    axes[0].barh(corr.index, corr.values, color=colors)
    axes[0].axvline(0, color="#111827", linewidth=0.8)
    axes[0].set_title("Correlation with HRI")
    axes[0].set_xlabel("Pearson r")
    axes[0].set_xlim(-0.68, 0.62)
    colors2 = ["#0f766e" if v < 0 else "#b91c1c" for v in prof.values]
    axes[1].barh(prof.index, prof.values, color=colors2)
    axes[1].axvline(0, color="#111827", linewidth=0.8)
    axes[1].set_title("CRITICAL versus noncritical mean difference")
    axes[1].set_xlabel("Relative difference (%)")
    axes[1].set_xlim(-52, 64)
    savefig(fig, "Figure_5_component_drivers")


def figure6_dashboard() -> None:
    if not DASHBOARD_SCREENSHOT.exists():
        return
    im = Image.open(DASHBOARD_SCREENSHOT).convert("RGB")
    im = ImageOps.expand(im, border=12, fill="#ffffff")
    target_width = 2244
    scale = target_width / im.width
    target_height = int(im.height * scale)
    im = im.resize((target_width, target_height), Image.Resampling.LANCZOS)
    out_png = FIG_DIR / "Figure_6_dashboard_prototype.png"
    out_pdf = FIG_DIR / "Figure_6_dashboard_prototype.pdf"
    im.save(out_png, dpi=(300, 300))
    fig, ax = plt.subplots(figsize=(target_width / 300, target_height / 300))
    ax.imshow(im)
    ax.axis("off")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def write_captions() -> None:
    captions = """# GOBS Figure Captions

**Figure 1. Study area and analytical building coverage for Delhi.** The workflow uses individual GOBS building footprints as the spatial unit and aggregates results to 11 administrative districts for interpretation.

**Figure 2. Building-level urban heat risk evaluation workflow.** Public building-stock and environmental variables are organized into thermal demand, vulnerability, and cooling-access components, combined into the Heat Risk Index, audited for consistency, and translated into planning outputs.

**Figure 3. Distribution of building-level Heat Risk Index values across Delhi.** Vertical lines mark the 40th, 70th, and 90th percentile thresholds used to classify buildings into LOW, MEDIUM, HIGH, and CRITICAL priority categories.

**Figure 4. Spatial distribution of heat risk in Delhi.** District-level summaries identify broad priority areas, while building-level HRI and CRITICAL-building density reveal localized concentrations of high-risk structures.

**Figure 5. Component drivers of HRI and comparison of CRITICAL and noncritical buildings.** Higher HRI is associated with higher thermal demand and vulnerability, lower cooling access, lower NDVI, and larger built form.

**Figure 6. Prototype decision-support dashboard for translating building-level HRI outputs into planning information.** Users can query buildings by district and risk category, inspect component scores, and generate structured mitigation guidance for expert review.
"""
    (OUTPUT_DIR / "GOBS_figure_captions.md").write_text(captions, encoding="utf-8")


def write_manifest() -> None:
    fig_files = sorted([p.name for p in FIG_DIR.glob("Figure_*.*")])
    table_files = sorted([p.name for p in TABLE_DIR.glob("Table_*.csv")])
    text = ["# Generated GOBS Manuscript Artifacts", "", "## Figures", ""]
    text.extend([f"- `figures/{name}`" for name in fig_files])
    text.extend(["", "## Tables", ""])
    text.extend([f"- `tables/{name}`" for name in table_files])
    text.append("")
    text.append("All tables and figures were generated from `data/final_buildings_hri.parquet` unless noted. Figure 6 is generated only when `assets/dashboard_prototype.png` is present.")
    manifest = "\n".join(text) + "\n"
    (OUTPUT_DIR / "GOBS_artifact_manifest.md").write_text(manifest, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    set_common_style()
    df = add_centroids(load_data())
    tables_md = build_tables(df)
    (OUTPUT_DIR / "GOBS_tables.md").write_text(tables_md, encoding="utf-8")
    figure1_study_area(df)
    figure2_workflow()
    figure3_distribution(df)
    figure4_spatial_patterns(df)
    figure5_component_profiles(df)
    figure6_dashboard()
    write_captions()
    write_manifest()
    print(f"Generated {len(list(FIG_DIR.glob('Figure_*.*')))} figure files in {FIG_DIR}")
    print(f"Generated {len(list(TABLE_DIR.glob('Table_*.csv')))} table CSV files in {TABLE_DIR}")
    print("Wrote GOBS_tables.md, GOBS_figure_captions.md, and GOBS_artifact_manifest.md")


if __name__ == "__main__":
    main()
