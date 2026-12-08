"""Build the input table of a population cartogram of Europe.

Joins two sources:

- Population: UN World Population Prospects 2024, total population (medium
  variant; years after 2023 are projections), in persons.
- Anchor points: Eurostat GISCO country label points (2020 release), in the
  European equal-area projection EPSG:3035 (meters). GISCO has no point for
  Kosovo, so one is given here in longitude / latitude and projected.

Downloads are cached in downloads/ (gitignored). Writes one row per country
with columns iso3, gisco_id, name, population, x, y.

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
    REPO_ROOT / "notebooks" / "experiments" / "data" / "europe_population.csv"
)

WPP_URL = (
    "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)"
    "/CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz"
)
GISCO_LABELS_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
    "/CNTR_LB_2020_3035.geojson"
)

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


def main():
    parser = argparse.ArgumentParser(
        description="Build the population cartogram input table."
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    table = build_table(args.year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} countries ({args.year}) to {args.output}")
    print(f"Total population: {table['population'].sum() / 1e6:.1f} million")


if __name__ == "__main__":
    main()
