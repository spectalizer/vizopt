"""Build the input data of population cartograms of Europe.

Joins three sources:

- Population: UN World Population Prospects 2024, total population (medium
  variant; years after 2023 are projections), in persons.
- Anchor points: Eurostat GISCO country label points (2020 release), in the
  European equal-area projection EPSG:3035 (meters). GISCO has no point for
  Kosovo, so one is given here in longitude / latitude and projected.
- Outlines: Eurostat GISCO country boundaries (2020 release, 1:20 million),
  in EPSG:3035, without parts outside EUROPE_BOX (overseas territories, the
  Canary Islands, the Azores, Madeira). GISCO draws Kosovo within Serbia, so
  the outlines have one region "Serbia (incl. Kosovo)" with both populations.

Downloads are cached in downloads/ (gitignored). Writes two files (also
gitignored) next to each other:

- europe_population.csv: one row per country (for Dorling cartograms), with
  columns iso3, gisco_id, name, wpp_name, group, population, x, y.
- europe_outlines.json: {"crs", "year", "regions": [{"iso3", "gisco_id",
  "name", "population", "label_point", "polygons"}]}, where polygons is the
  GeoJSON MultiPolygon nesting (polygons > rings > [x, y]), coordinates
  rounded to meters.

Usage:
    uv run python scripts/europe_population_data.py [--year 2025] [--output PATH]
"""

import argparse
import json
import math
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "downloads"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "notebooks"
    / "experiments"
    / "cartograms"
    / "data"
    / "europe_population.csv"
)

WPP_URL = (
    "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)"
    "/CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz"
)
GISCO_LABELS_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
    "/CNTR_LB_2020_3035.geojson"
)
GISCO_OUTLINES_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
    "/CNTR_RG_20M_2020_3035.geojson"
)

# Polygons whose mean vertex lies outside this box (x_min, y_min, x_max,
# y_max) in EPSG:3035 are dropped from the outlines.
EUROPE_BOX = (2.4e6, 1.0e6, 7.6e6, 5.5e6)

# Regions of the outlines that hold several countries of COUNTRIES:
# polygon owner -> (merged name, absorbed countries).
MERGED_OUTLINES = {"SRB": ("Serbia (incl. Kosovo)", ["XKX"])}

# Europe without Russia, with Türkiye and Cyprus. The South Caucasus (Georgia,
# Armenia, Azerbaijan) is left out for now.
COUNTRIES = {
    "EU": [
        "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN",
        "FRA", "DEU", "GRC", "HUN", "IRL", "ITA", "LVA", "LTU", "LUX",
        "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE",
    ],
    "EFTA": ["ISL", "LIE", "NOR", "CHE"],
    "Other West": ["GBR", "AND", "MCO", "SMR", "VAT"],
    "Western Balkans": ["ALB", "BIH", "MNE", "MKD", "SRB", "XKX"],
    "East": ["UKR", "BLR", "MDA", "TUR"],
}  # fmt: skip

# Anchor points missing from GISCO, as (name, GISCO-style id, lon, lat).
EXTRA_ANCHORS = {"XKX": ("Kosovo", "XK", 20.90, 42.60)}


def laea_europe(lon: float, lat: float) -> tuple[float, float]:
    """Project longitude / latitude (degrees, ETRS89) to EPSG:3035.

    Ellipsoidal Lambert azimuthal equal-area on GRS80, centered at 52°N 10°E,
    with false easting 4321000 m and false northing 3210000 m (IOGP Guidance
    Note 7-2, method 9820).

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.

    Returns:
        Easting x and northing y in meters.
    """
    a = 6378137.0
    e2 = 0.00669438002290  # GRS80 first eccentricity squared
    e = math.sqrt(e2)

    def q(phi):
        s = math.sin(phi)
        return (1 - e2) * (
            s / (1 - e2 * s * s) - math.log((1 - e * s) / (1 + e * s)) / (2 * e)
        )

    phi0, lam0 = math.radians(52.0), math.radians(10.0)
    phi, lam = math.radians(lat), math.radians(lon)
    q_p, q_0, q_phi = q(math.pi / 2), q(phi0), q(phi)
    r_q = a * math.sqrt(q_p / 2)
    beta0 = math.asin(q_0 / q_p)
    beta = math.asin(q_phi / q_p)
    b = r_q * math.sqrt(
        2
        / (
            1
            + math.sin(beta0) * math.sin(beta)
            + math.cos(beta0) * math.cos(beta) * math.cos(lam - lam0)
        )
    )
    d = (
        a
        * (math.cos(phi0) / math.sqrt(1 - e2 * math.sin(phi0) ** 2))
        / (r_q * math.cos(beta0))
    )
    x = 4321000.0 + b * d * math.cos(beta) * math.sin(lam - lam0)
    y = 3210000.0 + (b / d) * (
        math.cos(beta0) * math.sin(beta)
        - math.sin(beta0) * math.cos(beta) * math.cos(lam - lam0)
    )
    return x, y


def download(url: str) -> Path:
    """Download a file into the cache directory unless it is already there."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def load_population(year: int) -> pd.DataFrame:
    """Total population per ISO3 code for one year, from UN WPP 2024."""
    wpp = pd.read_csv(
        download(WPP_URL),
        usecols=["ISO3_code", "Location", "LocTypeName", "Variant", "Time", "PopTotal"],
        low_memory=False,
    )
    rows = wpp[
        (wpp["Time"] == year)
        & (wpp["Variant"] == "Medium")
        & (wpp["LocTypeName"] == "Country/Area")
    ]
    return pd.DataFrame(
        {
            "iso3": rows["ISO3_code"],
            "wpp_name": rows["Location"],
            "population": (rows["PopTotal"] * 1000).round().astype("int64"),
        }
    )


def load_anchors() -> pd.DataFrame:
    """Country label points in EPSG:3035, from GISCO plus EXTRA_ANCHORS."""
    with open(download(GISCO_LABELS_URL), encoding="utf-8") as f:
        features = json.load(f)["features"]
    rows = [
        {
            "iso3": feat["properties"]["ISO3_CODE"],
            "gisco_id": feat["properties"]["CNTR_ID"],
            "name": feat["properties"]["NAME_ENGL"],
            "x": feat["geometry"]["coordinates"][0],
            "y": feat["geometry"]["coordinates"][1],
        }
        for feat in features
    ]
    for iso3, (name, gisco_id, lon, lat) in EXTRA_ANCHORS.items():
        x, y = laea_europe(lon, lat)
        rows.append({"iso3": iso3, "gisco_id": gisco_id, "name": name, "x": x, "y": y})
    return pd.DataFrame(rows)


def build_table(year: int) -> pd.DataFrame:
    """Join population and anchor points for the countries in COUNTRIES."""
    iso3_codes = [code for codes in COUNTRIES.values() for code in codes]
    group = {code: g for g, codes in COUNTRIES.items() for code in codes}
    population = load_population(year).set_index("iso3")
    anchors = load_anchors().drop_duplicates("iso3").set_index("iso3")
    missing = {
        "population": sorted(set(iso3_codes) - set(population.index)),
        "anchor": sorted(set(iso3_codes) - set(anchors.index)),
    }
    if missing["population"] or missing["anchor"]:
        raise RuntimeError(f"Missing data: {missing}")
    table = anchors.loc[iso3_codes].join(population, how="left")
    table["group"] = [group[code] for code in table.index]
    table = table.reset_index()
    return table[
        ["iso3", "gisco_id", "name", "wpp_name", "group", "population", "x", "y"]
    ]


def _in_box(polygon) -> bool:
    outer = polygon[0]
    x = sum(p[0] for p in outer) / len(outer)
    y = sum(p[1] for p in outer) / len(outer)
    x_min, y_min, x_max, y_max = EUROPE_BOX
    return x_min <= x <= x_max and y_min <= y <= y_max


def build_outlines(table: pd.DataFrame) -> list[dict]:
    """One region per country outline, cropped to EUROPE_BOX.

    Args:
        table: The output of build_table.

    Returns:
        Regions in the format of europe_outlines.json.
    """
    with open(download(GISCO_OUTLINES_URL), encoding="utf-8") as f:
        features = {
            feat["properties"]["ISO3_CODE"]: feat for feat in json.load(f)["features"]
        }
    rows = table.set_index("iso3")
    absorbed = {code for _, codes in MERGED_OUTLINES.values() for code in codes}
    regions = []
    for iso3, row in rows.iterrows():
        if iso3 in absorbed:
            continue
        geometry = features[iso3]["geometry"]
        polygons = (
            geometry["coordinates"]
            if geometry["type"] == "MultiPolygon"
            else [geometry["coordinates"]]
        )
        polygons = [
            [[[round(x), round(y)] for x, y in ring] for ring in polygon]
            for polygon in polygons
            if _in_box(polygon)
        ]
        name, merged = MERGED_OUTLINES.get(str(iso3), (row["name"], []))
        population = int(row["population"] + sum(rows.loc[merged, "population"]))
        regions.append(
            {
                "iso3": iso3,
                "gisco_id": row["gisco_id"],
                "name": name,
                "population": population,
                "label_point": [round(row["x"]), round(row["y"])],
                "polygons": polygons,
            }
        )
    return regions


def main():
    parser = argparse.ArgumentParser(
        description="Build the population cartogram input table."
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path of the CSV table; the outlines JSON is written next to it.",
    )
    args = parser.parse_args()

    table = build_table(args.year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} countries ({args.year}) to {args.output}")
    print(f"Total population: {table['population'].sum() / 1e6:.1f} million")

    outlines_path = args.output.with_name("europe_outlines.json")
    regions = build_outlines(table)
    with open(outlines_path, "w", encoding="utf-8") as f:
        json.dump({"crs": "EPSG:3035", "year": args.year, "regions": regions}, f)
    print(f"Wrote {len(regions)} region outlines to {outlines_path}")


if __name__ == "__main__":
    main()
