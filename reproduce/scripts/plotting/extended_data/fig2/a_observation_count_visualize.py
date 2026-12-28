"""Map observations per 1° grid cell and mark the three trend regions."""

from pathlib import Path
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.patches import Rectangle
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

def find_project_root():
    """Find the repository root containing data and scripts directories."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "data").is_dir() and (parent / "scripts").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate the project root above {script_path}")


PROJECT_ROOT = find_project_root()
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "biology" / "merged_ocean_data_all_years_with_climatology.csv"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig2"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig2"

LON_RANGE = (210.0, 290.0)
LAT_RANGE = (-20.0, 20.0)
DEPTH_RANGE_M = (50.0, 300.0)
GRID_DEG = 1.0
CHUNK_SIZE = 500_000
ENCODING = "utf-8-sig"
SEP = ","
COLUMNS = {"lon": None, "lat": None, "depth": None}
DEPTH_MULTIPLIER = 1.0
FIGSIZE = (12, 6)
CMAP = "Blues"
COLOR_LEVELS = 10
COUNT_SATURATION_THRESHOLD = 1000
LETTER_COLOR = "white"  # Use "white", "none", or "transparent" to hide text.

# The trend scripts use west-longitude inputs. Convert them to 0–360° here.
TREND_REGIONS = {
    "a": {"lon": (-143.0, -140.0), "lat": (-9.0, -7.0)},
    "b": {"lon": (-111.0, -109.0), "lat": (-3.0, 2.0)},
    "c": {"lon": (-100.0, -93.0), "lat": (9.0, 14.0)},
}

ALIASES = {
    "lon": ["lon", "longitude", "long", "x"],
    "lat": ["lat", "latitude", "y"],
    "depth": ["depth", "depth_layer", "depth_m", "depth_std", "dep", "z"],
}


def resolve_columns(header):
    """Resolve longitude, latitude, and depth fields from the CSV header."""
    normalize = lambda value: re.sub(r"[^a-z0-9]", "", str(value).lower())
    lookup = {}
    for name in header:
        lookup.setdefault(normalize(name), []).append(name)

    resolved = {}
    for role, aliases in ALIASES.items():
        if COLUMNS[role] is not None:
            if COLUMNS[role] not in header:
                raise ValueError(
                    f"Configured {role} column {COLUMNS[role]!r} is absent. "
                    f"Available columns: {list(header)}"
                )
            resolved[role] = COLUMNS[role]
            continue
        for alias in aliases:
            matches = lookup.get(normalize(alias), [])
            if len(matches) > 1:
                raise ValueError(
                    f"Ambiguous {role} columns {matches}; set COLUMNS['{role}'] manually."
                )
            if matches:
                resolved[role] = matches[0]
                break
    if set(resolved) != {"lon", "lat", "depth"}:
        raise ValueError(
            f"Could not identify longitude, latitude, and depth columns. "
            f"Identified: {resolved}; available: {list(header)}"
        )
    return resolved


def validate_and_grid():
    """Validate region bounds and construct the 1° grid."""
    if GRID_DEG != 1.0:
        raise ValueError("This script is configured for exactly 1° x 1° grid cells.")
    lon_width = (LON_RANGE[1] - LON_RANGE[0]) % 360.0
    if lon_width == 0:
        raise ValueError("LON_RANGE must span a positive distance below 360 degrees.")
    lat_south, lat_north = LAT_RANGE
    depth_min, depth_max = DEPTH_RANGE_M
    if not (-90 <= lat_south < lat_north <= 90):
        raise ValueError("LAT_RANGE must be ascending and within [-90, 90].")
    if depth_min > depth_max:
        raise ValueError("DEPTH_RANGE_M must be ascending.")

    west = LON_RANGE[0] % 360.0
    # 1° bins with integer-degree edges and 0.5° centers.
    values = (west, lon_width, lat_south, lat_north)
    if not np.allclose(np.asarray(values) % 1.0, 0.0, atol=1e-9):
        raise ValueError(
            "For 0.5° cell centers, longitude and latitude region bounds "
            "must fall on integer-degree grid edges."
        )
    n_lon, n_lat = int(round(lon_width)), int(round(lat_north - lat_south))
    lon_edges = west + np.arange(n_lon + 1, dtype=float)
    lat_edges = lat_south + np.arange(n_lat + 1, dtype=float)
    return west, lon_width, lon_edges, lat_edges


def make_cache_path():
    """Return a stable NetCDF cache path for the configured count region."""
    def token(value):
        return f"{float(value):g}".replace("-", "m").replace(".", "p")

    filename = (
        f"observation_counts_lon{token(LON_RANGE[0])}_{token(LON_RANGE[1])}_"
        f"lat{token(LAT_RANGE[0])}_{token(LAT_RANGE[1])}_"
        f"depth{token(DEPTH_RANGE_M[0])}_{token(DEPTH_RANGE_M[1])}m.nc"
    )
    return PROCESSED_DIR / filename


def scan_observations(columns, west, lon_width, lat_edges, lon_edges):
    """Read the large source CSV in chunks and count records in each grid cell."""
    counts = np.zeros((len(lat_edges) - 1, len(lon_edges) - 1), dtype=np.int64)
    input_rows = 0
    retained_rows = 0
    usecols = list(columns.values())
    chunks = pd.read_csv(
        CSV_PATH, usecols=usecols, chunksize=CHUNK_SIZE,
        encoding=ENCODING, sep=SEP,
    )
    if tqdm is not None:
        progress = tqdm(chunks, desc="CSV chunks scanned", unit="chunk")
    else:
        print("Progress: scanning CSV chunks (install tqdm for a live progress bar).")
        progress = chunks

    for chunk_number, chunk in enumerate(progress, start=1):
        input_rows += len(chunk)
        lon = pd.to_numeric(chunk[columns["lon"]], errors="coerce").to_numpy(dtype=float)
        lat = pd.to_numeric(chunk[columns["lat"]], errors="coerce").to_numpy(dtype=float)
        depth = (
            pd.to_numeric(chunk[columns["depth"]], errors="coerce").to_numpy(dtype=float)
            * DEPTH_MULTIPLIER
        )

        lon_offset = (lon % 360.0 - west) % 360.0
        valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(depth)
        valid &= (lon_offset >= 0) & (lon_offset < lon_width)
        valid &= (lat >= LAT_RANGE[0]) & (lat < LAT_RANGE[1])
        valid &= (depth >= DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
        if valid.any():
            ix = np.floor(lon_offset[valid]).astype(int)
            iy = np.floor(lat[valid] - LAT_RANGE[0]).astype(int)
            np.add.at(counts, (iy, ix), 1)
            retained_rows += int(valid.sum())

        if tqdm is not None:
            progress.set_postfix(
                rows=f"{input_rows:,}", matched=f"{retained_rows:,}", refresh=False
            )
        elif chunk_number % 10 == 0:
            print(
                f"  Scanned {chunk_number:,} chunks / {input_rows:,} rows; "
                f"matched {retained_rows:,} observations."
            )
    return counts, input_rows, retained_rows


def load_or_count(columns, west, lon_width, lat_edges, lon_edges):
    """Load the NetCDF count cache or create it from the source CSV."""
    cache_path = make_cache_path()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        with xr.open_dataset(cache_path) as cached:
            counts = cached["observation_count"].values.astype(np.int64)
            input_rows = int(cached.attrs["input_rows"])
            retained_rows = int(cached.attrs["retained_rows"])
        print(f"Loaded count cache: {cache_path}")
        return counts, input_rows, retained_rows, True

    counts, input_rows, retained_rows = scan_observations(
        columns, west, lon_width, lat_edges, lon_edges
    )
    if retained_rows == 0:
        raise ValueError("No observations matched the configured count region.")
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    dataset = xr.Dataset(
        {"observation_count": (("lat", "lon"), counts)},
        coords={"lat": lat_centers, "lon": lon_centers},
        attrs={
            "input_rows": int(input_rows),
            "retained_rows": int(retained_rows),
            "lon_range": str(LON_RANGE),
            "lat_range": str(LAT_RANGE),
            "depth_range_m": str(DEPTH_RANGE_M),
            "grid_deg": float(GRID_DEG),
            "source_csv": str(CSV_PATH),
        },
    )
    temporary = cache_path.with_suffix(".partial.nc")
    dataset.to_netcdf(temporary, engine="scipy")
    os.replace(temporary, cache_path)
    print(f"Saved count cache: {cache_path}")
    return counts, input_rows, retained_rows, False


def main():
    """Create the observation-count map, reusing the NetCDF cache when available."""
    text_color = "none" if str(LETTER_COLOR).lower() == "transparent" else LETTER_COLOR
    file_suffix = "_no_letters" if str(LETTER_COLOR).lower() in {"white", "none", "transparent"} else ""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    west, lon_width, lon_edges, lat_edges = validate_and_grid()
    cache_path = make_cache_path()

    if cache_path.is_file():
        columns = None
        print(f"Using existing count cache; the source CSV is not required: {cache_path}")
    else:
        if not CSV_PATH.is_file():
            raise FileNotFoundError(
                f"Count cache not found and source CSV is missing: {CSV_PATH}"
            )
        header = pd.read_csv(CSV_PATH, nrows=0, encoding=ENCODING, sep=SEP).columns
        columns = resolve_columns(header)
        print("Column mapping:", columns)
        print(
            f"Counting observations in lon={LON_RANGE}, lat={LAT_RANGE}, "
            f"depth={DEPTH_RANGE_M} m, grid={GRID_DEG:g}° x {GRID_DEG:g}°."
        )

    counts, input_rows, retained_rows, cache_hit = load_or_count(
        columns, west, lon_width, lat_edges, lon_edges
    )
    if retained_rows == 0:
        raise ValueError("No observations matched these bounds; check ranges and column mapping.")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
    map_crs = ccrs.PlateCarree(central_longitude=210)
    geo_crs = ccrs.PlateCarree()
    count_max = int(counts.max())
    color_max = min(count_max, COUNT_SATURATION_THRESHOLD)
    boundaries = np.linspace(0, color_max, COLOR_LEVELS + 1)
    cmap = plt.get_cmap(CMAP, COLOR_LEVELS)
    norm = BoundaryNorm(boundaries, ncolors=cmap.N, clip=True)
    fig = plt.figure(figsize=FIGSIZE)
    ax = plt.axes(projection=map_crs)
    ax.set_rasterization_zorder(0)
    mesh = ax.pcolormesh(
        lon_edges, lat_edges, counts, cmap=cmap, norm=norm, shading="flat",
        rasterized=True, transform=geo_crs, zorder=-2,
    )
    ax.add_feature(
        cfeature.LAND, facecolor="lightgray", edgecolor="none", zorder=2
    )
    for label, region in TREND_REGIONS.items():
        west_lon, east_lon = (value % 360 for value in region["lon"])
        south_lat, north_lat = region["lat"]
        ax.add_patch(Rectangle(
            (west_lon, south_lat), east_lon - west_lon, north_lat - south_lat,
            fill=False, edgecolor="red", linewidth=1.8,
            transform=geo_crs, zorder=5,
        ))
    ax.set_extent(
        [LON_RANGE[0], LON_RANGE[1], LAT_RANGE[0], LAT_RANGE[1]],
        crs=geo_crs,
    )
    lon_tick_step = 10 if lon_width >= 60 else 10
    lon_ticks = np.arange(
        np.ceil(LON_RANGE[0] / lon_tick_step) * lon_tick_step,
        LON_RANGE[1] + 1e-9,
        lon_tick_step,
    )
    lat_ticks = np.arange(
        np.ceil(LAT_RANGE[0] / 5) * 5,
        LAT_RANGE[1] + 1e-9,
        5,
    )
    ax.set_xticks(lon_ticks, crs=geo_crs)
    ax.set_yticks(lat_ticks, crs=geo_crs)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=14, labelcolor=text_color)
    cbar = plt.colorbar(
        mesh, ax=ax, orientation="horizontal", pad=0.12,
        fraction=0.06, aspect=40, boundaries=boundaries, shrink=0.85,
        ticks=np.linspace(0, color_max, min(COLOR_LEVELS + 1, 6)),
        spacing="proportional", drawedges=True,
        extend="max" if count_max > COUNT_SATURATION_THRESHOLD else "neither",
    )
    if count_max > COUNT_SATURATION_THRESHOLD:
        tick_labels = [f"{int(round(value)):,}" for value in cbar.get_ticks()]
        tick_labels[-1] = f"≥{COUNT_SATURATION_THRESHOLD:,}"
        cbar.set_ticklabels(tick_labels)
    cbar.set_label("Observation count", fontsize=15, color=text_color)
    cbar.ax.tick_params(labelsize=13, labelcolor=text_color)
    ax.set_title(
        f"Observation counts ({DEPTH_RANGE_M[0]:g}–{DEPTH_RANGE_M[1]:g} m)",
        color=text_color,
    )

    filename = (
        f"a_observation_count_1deg_lon{LON_RANGE[0]:g}-{LON_RANGE[1]:g}"
        f"_lat{LAT_RANGE[0]:g}-{LAT_RANGE[1]:g}"
        f"_depth{DEPTH_RANGE_M[0]:g}-{DEPTH_RANGE_M[1]:g}m-10lev{file_suffix}.svg"
    )
    map_path = OUTPUT_DIR / filename
    fig.savefig(map_path, format="svg", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Input rows: {input_rows:,}; observations counted: {retained_rows:,}")
    print("Counts source: temporary cache (no CSV scan)." if cache_hit else "Counts source: source CSV scan.")
    print(f"Grid cells: {counts.size:,}; nonzero cells: {int((counts > 0).sum()):,}; "
          f"maximum count: {int(counts.max()):,}")
    print(f"Saved map: {map_path}")


if __name__ == "__main__":
    main()

