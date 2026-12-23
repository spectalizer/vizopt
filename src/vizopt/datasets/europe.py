"""Population and outlines of European countries.

Joins two sources:

- Population: UN World Population Prospects 2024, total population (medium
  variant; years after 2023 are projections), in persons.
- Outlines and label points: Natural Earth 1:50 million countries, projected to
  the European equal-area projection EPSG:3035 (meters), without parts outside
  _EUROPE_BOX (overseas territories, the Canary Islands, the Azores, Madeira).

Natural Earth draws borders by de facto control. _REASSIGNED moves the areas
that the UN population figures count elsewhere, so that both sources describe
the same countries.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import pandas as pd
from matplotlib.path import Path as Outline

from ._download import download

_WPP_URL = (
    "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)"
    "/CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz"
)
_COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2"
    "/geojson/ne_50m_admin_0_countries.geojson"
)

# Polygons whose mean vertex lies outside this box (x_min, y_min, x_max,
# y_max) in EPSG:3035 are dropped from the outlines.
_EUROPE_BOX = (2.4e6, 1.0e6, 7.6e6, 5.5e6)

# Areas joined to the country that the UN population figures count them in:
# country -> (Natural Earth code of the source, a point (lon, lat) in the area).
_REASSIGNED = {
    "UKR": ("RUS", (34.1, 44.95)),  # Crimea
    "CYP": ("CYN", (33.4, 35.28)),  # Northern Cyprus
}

# Natural Earth codes that differ from ISO3, and names replaced by current ones.
_NATURAL_EARTH_CODES = {"XKX": "KOS"}
_NAMES = {"CZE": "Czechia", "TUR": "Türkiye"}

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


class EuropeRegion(TypedDict):
    """One region of the map of Europe, JSON-serializable.

    Attributes:
        iso3: ISO 3166-1 alpha-3 code (XKX for Kosovo).
        iso2: ISO 3166-1 alpha-2 code (XK for Kosovo).
        name: English name.
        population: Number of persons.
        label_point: Point `[x, y]` inside the region, in EPSG:3035 meters.
        polygons: Outline in the nesting of GeoJSON MultiPolygon coordinates
            (polygons > rings > `[x, y]`), in EPSG:3035, rounded to meters.
    """

    iso3: str
    iso2: str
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
        table: One row per country, with columns iso3, iso2, name,
            wpp_name, group, population, x, y (label point).
        outlines: One region per country, in the order of the table.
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
    variant, projections after 2023), outlines and label points from Natural
    Earth (1:50 million), in the equal-area projection EPSG:3035. Borders follow
    the UN population figures: Crimea is part of Ukraine, Northern Cyprus part
    of Cyprus, and Kosovo is separate from Serbia.

    Natural Earth is in the public domain. For the population, credit "United
    Nations, Department of Economic and Social Affairs, Population Division
    (2024). World Population Prospects 2024"; the UN publishes its reports on
    this data under CC BY 3.0 IGO.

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
    population = _load_population(year, cache_dir)
    with open(download(_COUNTRIES_URL, cache_dir), encoding="utf-8") as f:
        features = {
            feat["properties"]["ADM0_A3"]: feat for feat in json.load(f)["features"]
        }
    table = _build_table(population, features)
    return EuropePopulation(
        year=year,
        crs="EPSG:3035",
        table=table,
        outlines=_build_outlines(table, features),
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


def _build_table(population: pd.DataFrame, features: dict[str, dict]) -> pd.DataFrame:
    """Join population and label points for the countries in _COUNTRIES.

    Args:
        population: The output of _load_population.
        features: GeoJSON features by Natural Earth country code.

    Returns:
        The table of EuropePopulation.
    """
    counts = population.set_index("iso3")
    iso3_codes = [code for codes in _COUNTRIES.values() for code in codes]
    missing = {
        "population": sorted(set(iso3_codes) - set(counts.index)),
        "outline": [
            code
            for code in iso3_codes
            if _NATURAL_EARTH_CODES.get(code, code) not in features
        ],
    }
    if missing["population"] or missing["outline"]:
        raise RuntimeError(f"Missing data: {missing}")
    rows = []
    for group, codes in _COUNTRIES.items():
        for iso3 in codes:
            properties = features[_NATURAL_EARTH_CODES.get(iso3, iso3)]["properties"]
            x, y = _laea_europe(properties["LABEL_X"], properties["LABEL_Y"])
            rows.append(
                {
                    "iso3": iso3,
                    "iso2": properties["ISO_A2_EH"],
                    "name": _NAMES.get(iso3, properties["NAME_EN"]),
                    "wpp_name": counts.loc[iso3, "wpp_name"],
                    "group": group,
                    "population": counts.loc[iso3, "population"],
                    "x": x,
                    "y": y,
                }
            )
    return pd.DataFrame(rows)


def _polygons(feature: dict) -> list:
    geometry = feature["geometry"]
    if geometry["type"] == "MultiPolygon":
        return geometry["coordinates"]
    return [geometry["coordinates"]]


def _merge_rings(first: list, second: list) -> list:
    """Outline of the union of two areas that touch along one shared border.

    Args:
        first: Closed ring of vertices.
        second: Closed ring with the same orientation, and with the same
            vertices as the first along the shared border.

    Returns:
        The closed ring around both.
    """
    edges = set()
    for ring in (first, second):
        points = [tuple(point) for point in ring]
        edges.update(zip(points, points[1:]))
    # The shared border is run through once in each direction.
    following = {a: b for a, b in edges if (b, a) not in edges}
    start = next(iter(following))
    merged = [start]
    while len(merged) == 1 or merged[-1] != start:
        if merged[-1] not in following:
            raise RuntimeError("The outlines do not share exactly one border.")
        merged.append(following.pop(merged[-1]))
    if following:
        raise RuntimeError("The outlines do not share exactly one border.")
    return [list(point) for point in merged]


def _join_area(polygons: list, area: list) -> list:
    """Join a polygon to the one of several polygons that it shares a border with."""
    points = {tuple(point) for point in area[0]}
    shared = [len(points & {tuple(p) for p in polygon[0]}) for polygon in polygons]
    i = shared.index(max(shared))
    merged = [_merge_rings(polygons[i][0], area[0]), *polygons[i][1:], *area[1:]]
    return [*polygons[:i], merged, *polygons[i + 1 :]]


def _in_box(polygon) -> bool:
    outer = polygon[0]
    x = sum(p[0] for p in outer) / len(outer)
    y = sum(p[1] for p in outer) / len(outer)
    x_min, y_min, x_max, y_max = _EUROPE_BOX
    return x_min <= x <= x_max and y_min <= y <= y_max


def _build_outlines(
    table: pd.DataFrame, features: dict[str, dict]
) -> list[EuropeRegion]:
    """One region per country, cropped to _EUROPE_BOX.

    Args:
        table: The output of _build_table.
        features: GeoJSON features by Natural Earth country code.

    Returns:
        The regions, in the order of the table.
    """
    regions = []
    for row in table.to_dict("records"):
        iso3 = str(row["iso3"])
        polygons = _polygons(features[_NATURAL_EARTH_CODES.get(iso3, iso3)])
        if iso3 in _REASSIGNED:
            source, point = _REASSIGNED[iso3]
            (area,) = [
                polygon
                for polygon in _polygons(features[source])
                if Outline(polygon[0]).contains_point(point)
            ]
            polygons = _join_area(polygons, area)
        projected = [
            [[_laea_europe(*point) for point in ring] for ring in polygon]
            for polygon in polygons
        ]
        regions.append(
            EuropeRegion(
                iso3=iso3,
                iso2=row["iso2"],
                name=row["name"],
                population=int(row["population"]),
                label_point=[round(row["x"]), round(row["y"])],
                polygons=[
                    [[[round(x), round(y)] for x, y in ring] for ring in polygon]
                    for polygon in projected
                    if _in_box(polygon)
                ],
            )
        )
    return regions
