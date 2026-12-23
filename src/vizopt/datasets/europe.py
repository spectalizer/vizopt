"""Population and outlines of European countries.

Joins three sources:

- Population: UN World Population Prospects 2024, total population (medium
  variant; years after 2023 are projections), in persons.
- Anchor points: Eurostat GISCO country label points (2020 release), in the
  European equal-area projection EPSG:3035 (meters). GISCO has no point for
  Kosovo, so one is given here in longitude / latitude and projected.
- Outlines: Eurostat GISCO country boundaries (2020 release, 1:20 million),
  in EPSG:3035, without parts outside _EUROPE_BOX (overseas territories, the
  Canary Islands, the Azores, Madeira). GISCO draws Kosovo within Serbia, so
  the outlines have one region "Serbia (incl. Kosovo)" with both populations.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import pandas as pd

from ._download import download

_WPP_URL = (
    "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)"
    "/CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz"
)
_GISCO_LABELS_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
    "/CNTR_LB_2020_3035.geojson"
)
_GISCO_OUTLINES_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
    "/CNTR_RG_20M_2020_3035.geojson"
)

# Polygons whose mean vertex lies outside this box (x_min, y_min, x_max,
# y_max) in EPSG:3035 are dropped from the outlines.
_EUROPE_BOX = (2.4e6, 1.0e6, 7.6e6, 5.5e6)

# Regions of the outlines that hold several countries of _COUNTRIES:
# polygon owner -> (merged name, absorbed countries).
_MERGED_OUTLINES = {"SRB": ("Serbia (incl. Kosovo)", ["XKX"])}

# Europe without Russia, with Türkiye and Cyprus. The South Caucasus (Georgia,
# Armenia, Azerbaijan) is left out for now.
_COUNTRIES = {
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
_EXTRA_ANCHORS = {"XKX": ("Kosovo", "XK", 20.90, 42.60)}


class EuropeRegion(TypedDict):
    """One region of the map of Europe, JSON-serializable.

    Attributes:
        iso3: ISO 3166-1 alpha-3 code.
        gisco_id: Two-letter code used by Eurostat.
        name: English name.
        population: Number of persons.
        label_point: Point `[x, y]` inside the region, in EPSG:3035 meters.
        polygons: Outline in the nesting of GeoJSON MultiPolygon coordinates
            (polygons > rings > `[x, y]`), in EPSG:3035, rounded to meters.
    """

    iso3: str
    gisco_id: str
    name: str
    population: int
    label_point: list[int]
    polygons: list[list[list[list[int]]]]


@dataclass(frozen=True)
class EuropePopulation:
    """Population and outlines of European countries for one year.

    Attributes:
        year: Year of the population figures.
        crs: Coordinate reference system of all coordinates.
        table: One row per country, with columns iso3, gisco_id, name,
            wpp_name, group, population, x, y (label point).
        outlines: One region per outline. Serbia and Kosovo share one, so there
            are fewer regions than rows in the table.
    """

    year: int
    crs: str
    table: pd.DataFrame
    outlines: list[EuropeRegion]


def europe_population(
    year: int = 2025, cache_dir: str | Path | None = None
) -> EuropePopulation:
    """Population and outlines of European countries, for cartograms.

    Covers Europe without Russia and the South Caucasus, with Türkiye and
    Cyprus. Populations come from UN World Population Prospects 2024 (medium
    variant, projections after 2023), label points and outlines from Eurostat
    GISCO, in the equal-area projection EPSG:3035.

    Terms of use:

    - Label points and outlines: not for commercial purposes, unless licensed
      by EuroGeographics. Publications must show the notice
      "© EuroGeographics for the administrative boundaries" (translated to
      their language) in the map legend and on the introductory page. See
      https://ec.europa.eu/eurostat/web/gisco/geodata/administrative-units
    - Population: credit "United Nations, Department of Economic and Social
      Affairs, Population Division (2024). World Population Prospects 2024".
      The UN publishes its reports on this data under CC BY 3.0 IGO.

    The first call downloads about 20 MB; later calls work offline.

    Args:
        year: Year of the population figures, from 1950 to 2100.
        cache_dir: Directory of the downloaded files. None for the per-user
            cache directory of the platform, e.g. `~/.cache/vizopt` on Linux.

    Returns:
        The table of countries and their outlines.

    Raises:
        ValueError: If there is no population data for the year.
    """
    table = _build_table(year, cache_dir)
    return EuropePopulation(
        year=year,
        crs="EPSG:3035",
        table=table,
        outlines=_build_outlines(table, cache_dir),
    )


def _laea_europe(lon: float, lat: float) -> tuple[float, float]:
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


def _load_population(year: int, cache_dir: str | Path | None) -> pd.DataFrame:
    """Total population per ISO3 code for one year, from UN WPP 2024."""
    wpp = pd.read_csv(
        download(_WPP_URL, cache_dir),
        usecols=["ISO3_code", "Location", "LocTypeName", "Variant", "Time", "PopTotal"],
        low_memory=False,
    )
    rows = wpp[
        (wpp["Time"] == year)
        & (wpp["Variant"] == "Medium")
        & (wpp["LocTypeName"] == "Country/Area")
    ]
    if rows.empty:
        raise ValueError(
            f"No population data for {year}, only for "
            f"{wpp['Time'].min()} to {wpp['Time'].max()}."
        )
    return pd.DataFrame(
        {
            "iso3": rows["ISO3_code"],
            "wpp_name": rows["Location"],
            "population": (rows["PopTotal"] * 1000).round().astype("int64"),
        }
    )


def _load_anchors(cache_dir: str | Path | None) -> pd.DataFrame:
    """Country label points in EPSG:3035, from GISCO plus _EXTRA_ANCHORS."""
    with open(download(_GISCO_LABELS_URL, cache_dir), encoding="utf-8") as f:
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
    for iso3, (name, gisco_id, lon, lat) in _EXTRA_ANCHORS.items():
        x, y = _laea_europe(lon, lat)
        rows.append({"iso3": iso3, "gisco_id": gisco_id, "name": name, "x": x, "y": y})
    return pd.DataFrame(rows)


def _build_table(year: int, cache_dir: str | Path | None) -> pd.DataFrame:
    """Join population and anchor points for the countries in _COUNTRIES."""
    iso3_codes = [code for codes in _COUNTRIES.values() for code in codes]
    group = {code: g for g, codes in _COUNTRIES.items() for code in codes}
    population = _load_population(year, cache_dir).set_index("iso3")
    anchors = _load_anchors(cache_dir).drop_duplicates("iso3").set_index("iso3")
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
    x_min, y_min, x_max, y_max = _EUROPE_BOX
    return x_min <= x <= x_max and y_min <= y <= y_max


def _build_outlines(
    table: pd.DataFrame, cache_dir: str | Path | None
) -> list[EuropeRegion]:
    """One region per country outline, cropped to _EUROPE_BOX.

    Args:
        table: The output of _build_table.
        cache_dir: Directory of the downloaded files.

    Returns:
        The regions, in the order of the table.
    """
    with open(download(_GISCO_OUTLINES_URL, cache_dir), encoding="utf-8") as f:
        features = {
            feat["properties"]["ISO3_CODE"]: feat for feat in json.load(f)["features"]
        }
    rows = table.set_index("iso3")
    absorbed = {code for _, codes in _MERGED_OUTLINES.values() for code in codes}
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
        name, merged = _MERGED_OUTLINES.get(str(iso3), (row["name"], []))
        population = int(row["population"] + sum(rows.loc[merged, "population"]))
        regions.append(
            {
                "iso3": str(iso3),
                "gisco_id": row["gisco_id"],
                "name": name,
                "population": population,
                "label_point": [round(row["x"]), round(row["y"])],
                "polygons": polygons,
            }
        )
    return regions
