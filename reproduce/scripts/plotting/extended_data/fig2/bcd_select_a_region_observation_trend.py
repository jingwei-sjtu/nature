"""Plot regional dissolved-oxygen observations and OLS trends for three regions."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress


def find_project_root():
    """Find the repository root containing data and scripts directories."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "data").is_dir() and (parent / "scripts").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate the project root above {script_path}")


PROJECT_ROOT = find_project_root()
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "biology" / "merged_ocean_data_all_years_with_climatology.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig2"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig2"

REGIONS = {
    "a": {"lon": (-143.0, -140.0), "lat": (-9.0, -7.0)},
    "b": {"lon": (-111.0, -109.0), "lat": (-3.0, 2.0)},
    "c": {"lon": (-100.0, -93.0), "lat": (9.0, 14.0)},
}
DEPTH_RANGE_M = (50.0, 300.0)
YEAR_RANGE = (1980, 2025)
CHUNK_SIZE = 500_000
ENCODING = "utf-8-sig"
SEP = ","
DATE_FORMAT = None
OXYGEN_MULTIPLIER = 1.0
OXYGEN_UNIT = "μmol kg⁻¹"
LETTER_COLOR = "black"  # Use "white", "none", or "transparent" to hide text.
DEPTH_MULTIPLIER = 1.0
OXYGEN_VALID_RANGE = (0.0, 600.0)
QC_ALLOWED = {}
COLUMNS = {"lon": None, "lat": None, "depth": None, "oxygen": None,
           "date": None, "year": None, "month": None, "day": None}
ALIASES = {
    "lon": ["lon", "longitude", "long", "x"],
    "lat": ["lat", "latitude", "y"],
    "depth": ["depth", "depth_layer", "depth_m", "depth_std", "dep", "z"],
    "oxygen": ["oxygen", "o2", "do", "doxy", "oxy", "oxy_conc",
               "oxygen_concentration", "dissolved_oxygen"],
    "date": ["date", "datetime", "timestamp", "time", "observation_date"],
    "year": ["year", "yyyy", "yr"],
    "month": ["month", "mon", "mm"],
    "day": ["day", "dd"],
}


def resolve_columns(header):
    """Resolve location, depth, oxygen, and time columns from a CSV header."""
    normalize = lambda value: re.sub(r"[^a-z0-9]", "", str(value).lower())
    lookup = {}
    for name in header:
        lookup.setdefault(normalize(name), []).append(name)
    found = {}
    for role, aliases in ALIASES.items():
        if COLUMNS[role] is not None:
            if COLUMNS[role] not in header:
                raise ValueError(f"Configured column {COLUMNS[role]!r} is absent from CSV.")
            found[role] = COLUMNS[role]
            continue
        for alias in aliases:
            matches = lookup.get(normalize(alias), [])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous {role} columns {matches}; set COLUMNS manually.")
            if matches:
                found[role] = matches[0]
                break
    if not {"lon", "lat", "depth", "oxygen"}.issubset(found):
        raise ValueError(f"Required data columns were not found. Mapping={found}; header={list(header)}")
    if not ({"year", "date"} & found.keys()):
        raise ValueError("The source CSV must have a year or date column.")
    if not set(QC_ALLOWED).issubset(header):
        raise ValueError("A configured quality-control column is absent from the CSV.")
    return found


def region_token(value):
    """Format a coordinate for region-specific cache and output names."""
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def cache_path_for(region):
    """Build a unique cache path from region, depth, and year bounds."""
    lon_w, lon_e = region["lon"]
    lat_s, lat_n = region["lat"]
    filename = (
        f"DO_observations_lon{region_token(lon_w)}_{region_token(lon_e)}_"
        f"lat{region_token(lat_s)}_{region_token(lat_n)}_"
        f"depth{region_token(DEPTH_RANGE_M[0])}_{region_token(DEPTH_RANGE_M[1])}m_"
        f"years{YEAR_RANGE[0]}_{YEAR_RANGE[1]}.nc"
    )
    return PROCESSED_DIR / filename


def longitude_mask(longitude, bounds):
    """Return a mask for values in a longitude interval that may cross 0°."""
    west, east = bounds
    width = (east - west) % 360.0
    if width == 0:
        raise ValueError("Longitude bounds must describe a positive region narrower than 360°.")
    return ((longitude % 360.0 - west % 360.0) % 360.0) < width


def parse_dates(chunk, columns):
    """Convert source year/date columns to dates."""
    if "year" in columns:
        year = pd.to_numeric(chunk[columns["year"]], errors="coerce")
        month = pd.to_numeric(chunk[columns["month"]], errors="coerce") if "month" in columns else 1
        day = pd.to_numeric(chunk[columns["day"]], errors="coerce") if "day" in columns else 1
        return pd.to_datetime(dict(year=year, month=month, day=day), errors="coerce")
    return pd.to_datetime(chunk[columns["date"]].astype("string"), format=DATE_FORMAT,
                          errors="coerce", utc=True)


def scan_missing_regions(columns, regions):
    """Scan the source CSV once and collect records for each uncached region."""
    usecols = sorted(set(columns.values()) | set(QC_ALLOWED))
    collected = {label: [] for label in regions}
    input_rows = 0

    for chunk in pd.read_csv(CSV_PATH, usecols=usecols, chunksize=CHUNK_SIZE,
                             encoding=ENCODING, sep=SEP):
        input_rows += len(chunk)
        records = pd.DataFrame(index=chunk.index)
        for role in ("lon", "lat", "depth", "oxygen"):
            records[role] = pd.to_numeric(chunk[columns[role]], errors="coerce")
        records["depth"] *= DEPTH_MULTIPLIER
        records["oxygen"] *= OXYGEN_MULTIPLIER
        dates = parse_dates(chunk, columns)
        records["year"] = dates.dt.year
        records["time"] = records["year"] + (dates.dt.dayofyear - 1) / np.where(
            dates.dt.is_leap_year, 366, 365
        )
        valid_base = np.isfinite(records).all(axis=1)
        valid_base &= records["depth"].between(*DEPTH_RANGE_M)
        valid_base &= records["year"].between(*YEAR_RANGE)
        valid_base &= records["oxygen"].between(*OXYGEN_VALID_RANGE)
        for name, allowed in QC_ALLOWED.items():
            valid_base &= chunk[name].astype(str).isin([str(value) for value in allowed])

        for label, region in regions.items():
            valid = valid_base.copy()
            valid &= longitude_mask(records["lon"], region["lon"])
            valid &= records["lat"].between(*region["lat"], inclusive="left")
            selected = records.loc[valid, ["year", "time", "oxygen"]].copy()
            selected["year"] = selected["year"].astype(np.int32)
            if len(selected):
                collected[label].append(selected)

    result = {}
    for label, parts in collected.items():
        if not parts:
            raise ValueError(f"No valid observations found in region {label}.")
        result[label] = pd.concat(parts, ignore_index=True).sort_values("time")
    return result, input_rows


def save_region_cache(records, input_rows, region, path):
    """Save selected observation records to a region-specific NetCDF file."""
    dataset = xr.Dataset(
        {
            "year": ("observation", records["year"].to_numpy(dtype=np.int32)),
            "time": ("observation", records["time"].to_numpy(dtype=float)),
            "oxygen": ("observation", records["oxygen"].to_numpy(dtype=float)),
        },
        attrs={
            "input_rows": int(input_rows),
            "retained_rows": int(len(records)),
            "lon_range": str(region["lon"]),
            "lat_range": str(region["lat"]),
            "depth_range_m": str(DEPTH_RANGE_M),
            "year_range": str(YEAR_RANGE),
            "source_csv": str(CSV_PATH),
        },
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.nc")
    dataset.to_netcdf(temporary, engine="scipy")
    temporary.replace(path)
    print(f"Saved regional cache: {path}")


def load_region_cache(path):
    """Load selected observations and row counts from NetCDF."""
    with xr.open_dataset(path) as dataset:
        required = ("year", "time", "oxygen")
        if not set(required).issubset(dataset.data_vars):
            raise ValueError(f"Regional cache is missing required variables: {path}")
        records = pd.DataFrame({name: dataset[name].values for name in required})
        input_rows = int(dataset.attrs.get("input_rows", len(records)))
    print(f"Loaded regional cache: {path}")
    return records.sort_values("time"), {"input": input_rows, "region": len(records)}


def load_region_cache(path):
    """Load selected observations and row counts from NetCDF."""
    with xr.open_dataset(path) as dataset:
        required = ("year", "time", "oxygen")
        if not set(required).issubset(dataset.data_vars):
            raise ValueError(f"Regional cache is missing required variables: {path}")
        records = pd.DataFrame({name: dataset[name].values for name in required})
        input_rows = int(dataset.attrs.get("input_rows", len(records)))
    print(f"Loaded regional cache: {path}")
    return records.sort_values("time"), {"input": input_rows, "region": len(records)}


def longitude_label(value):
    """Format a longitude in east/west notation."""
    value = (float(value) + 180.0) % 360.0 - 180.0
    return f"{abs(value):g}°{'E' if value >= 0 else 'W'}"


def latitude_label(value):
    """Format a latitude in north/south notation."""
    return f"{abs(float(value)):g}°{'N' if value >= 0 else 'S'}"


def save_shared_legend(text_color):
    """Save the data-series key as a standalone, transparent SVG."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=5,
               markerfacecolor="0.55", markeredgecolor="none", alpha=0.45),
        Line2D([], [], linestyle="none", marker="x", markersize=6,
               color="#222222", markeredgewidth=1.2),
        Line2D([], [], color="#b33b32", linewidth=2),
    ]
    hide_legend_text = str(text_color).lower() in {"none", "white", "transparent"}
    labels = ["", "", ""] if hide_legend_text else [
        "Observations", "Annual regional mean", "Linear fit"
    ]
    fig, ax = plt.subplots(figsize=(6.4, 0.55))
    ax.axis("off")
    ax.legend(handles, labels, loc="center", ncol=3, frameon=False,
              handlelength=1.8, handletextpad=0.5, columnspacing=2.5,
              labelcolor="black")
    fig.savefig(
        OUTPUT_DIR / "bcd_region_trend_legend.svg",
        format="svg", bbox_inches="tight", transparent=True,
    )
    plt.close(fig)


def plot_region(label, region, raw, audit, text_color, file_suffix):
    """Calculate and plot annual mean DO and its linear trend for one region."""
    yearly = raw.groupby("year").oxygen.agg(["sum", "count"]).sort_index()
    yearly["oxygen_mean"] = yearly["sum"] / yearly["count"]
    annual = yearly.reset_index().rename(columns={"sum": "oxygen_sum", "count": "n_observations"})
    if len(annual) < 3:
        raise ValueError(f"Region {label} has only {len(annual)} observed years.")

    fit = linregress(annual["year"].to_numpy(float), annual["oxygen_mean"].to_numpy(float))
    slope = fit.slope * 10.0
    lon_bounds = region["lon"]
    lat_bounds = region["lat"]
    name = (
        f"{longitude_label(lon_bounds[0])}-{longitude_label(lon_bounds[1])}_"
        f"{latitude_label(lat_bounds[0])}-{latitude_label(lat_bounds[1])}_"
        f"{DEPTH_RANGE_M[0]:g}-{DEPTH_RANGE_M[1]:g}m_{YEAR_RANGE[0]}-{YEAR_RANGE[1]}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "text.color": text_color, "axes.labelcolor": text_color,
                         "axes.titlecolor": text_color})
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(
        raw["time"], raw["oxygen"], s=8, color="0.55", alpha=0.28,
        edgecolors="none", rasterized=True, zorder=1,
    )
    ax.scatter(
        annual["year"], annual["oxygen_mean"], s=42, color="#222222",
        marker="x", linewidths=1.2, zorder=3,
    )
    line_x = np.array([annual["year"].min(), annual["year"].max()], dtype=float)
    ax.plot(
        line_x, fit.intercept + fit.slope * line_x, color="#b33b32", linewidth=2,
        zorder=2,
    )
    ax.set_xlim(YEAR_RANGE[0] - 0.5, YEAR_RANGE[1] + 1)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Dissolved oxygen ({OXYGEN_UNIT})")
    ax.set_title(f"Region {label}")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(axis="both", direction="out", top=False, right=False,
                   width=1.5, labelcolor=text_color)
    ax.text(
        0.02, 0.98,
        f"Trend={slope:+.2f} {OXYGEN_UNIT} decade⁻¹\n"
        f"R²={fit.rvalue ** 2:.3f}",
        transform=ax.transAxes, va="top", color=text_color,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    fig.tight_layout()
    figure_prefix = {"a": "b", "b": "c", "c": "d"}[label]
    plot_path = OUTPUT_DIR / f"{figure_prefix}_region_{label}_annual_DO_trend_{name}{file_suffix}.svg"
    fig.savefig(plot_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Region {label}: {audit['region']:,} observations, {len(annual)} years")
    print(f"Saved plot: {plot_path}")


def main():
    """Create trend plots for regions a, b, and c."""
    text_color = "none" if str(LETTER_COLOR).lower() == "transparent" else LETTER_COLOR
    file_suffix = "_no_letters" if str(LETTER_COLOR).lower() in {"white", "none", "transparent"} else ""
    save_shared_legend(text_color)
    missing = {
        label: region
        for label, region in REGIONS.items()
        if not cache_path_for(region).is_file()
    }
    if missing:
        if not CSV_PATH.is_file():
            paths = "\n".join(str(cache_path_for(region)) for region in missing.values())
            raise FileNotFoundError(
                f"Regional cache files are missing and source CSV is unavailable:\n{paths}\n{CSV_PATH}"
            )
        header = pd.read_csv(CSV_PATH, nrows=0, encoding=ENCODING, sep=SEP).columns
        columns = resolve_columns(header)
        print("Column mapping:", columns)
        scanned, input_rows = scan_missing_regions(columns, missing)
        for label, region in missing.items():
            records = scanned[label]
            save_region_cache(records, input_rows, region, cache_path_for(region))

    for label, region in REGIONS.items():
        raw, audit = load_region_cache(cache_path_for(region))
        plot_region(label, region, raw, audit, text_color, file_suffix)


if __name__ == "__main__":
    main()


