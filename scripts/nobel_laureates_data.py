"""Count Nobel Prize laureates per country of birth, for cartograms.

Source: the official Nobel Prize API (api.nobelprize.org, version 2.1). Every
person counts once, whatever their number of prizes, in the country that their
birthplace belongs to today. Organizations and people whose birthplace is not
given have no country and are left out.

The download is cached in downloads/ (gitignored); use --refresh to get the
latest laureates. Writes nobel_laureates.csv (also gitignored), with columns
iso3, country, laureates. The iso3 code is only filled in for countries of
europe_population_data.py.

Usage:
    uv run python scripts/nobel_laureates_data.py [--refresh] [--output PATH]
"""

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "downloads" / "nobel_laureates.json"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "notebooks"
    / "experiments"
    / "cartograms"
    / "data"
    / "nobel_laureates.csv"
)
API_URL = "https://api.nobelprize.org/2.1/laureates?limit=5000"

# Places that the API lists apart from the country they belong to.
PART_OF = {
    "Scotland": "United Kingdom",
    "Northern Ireland": "United Kingdom",
    "Faroe Islands (Denmark)": "Denmark",
    "Guadeloupe, France": "France",
}

# Country names of the API -> ISO3 code, for europe_population_data.py.
ISO3 = {
    "Albania": "ALB", "Andorra": "AND", "Austria": "AUT", "Belarus": "BLR",
    "Belgium": "BEL", "Bosnia and Herzegovina": "BIH", "Bulgaria": "BGR",
    "Croatia": "HRV", "Cyprus": "CYP", "Czech Republic": "CZE",
    "Denmark": "DNK", "Estonia": "EST", "Finland": "FIN", "France": "FRA",
    "Germany": "DEU", "Greece": "GRC", "Hungary": "HUN", "Iceland": "ISL",
    "Ireland": "IRL", "Italy": "ITA", "Kosovo": "XKX", "Latvia": "LVA",
    "Liechtenstein": "LIE", "Lithuania": "LTU", "Luxembourg": "LUX",
    "Malta": "MLT", "Moldova": "MDA", "Monaco": "MCO", "Montenegro": "MNE",
    "North Macedonia": "MKD", "Norway": "NOR", "Poland": "POL",
    "Portugal": "PRT", "Romania": "ROU", "San Marino": "SMR",
    "Serbia": "SRB", "Slovakia": "SVK", "Slovenia": "SVN", "Spain": "ESP",
    "Sweden": "SWE", "Switzerland": "CHE", "the Netherlands": "NLD",
    "Turkey": "TUR", "Ukraine": "UKR", "United Kingdom": "GBR",
}  # fmt: skip

# European according to the API, but not on the map of Europe.
NOT_ON_MAP = {"Russia"}


def load_laureates(refresh: bool = False) -> list[dict]:
    """All laureates (people and organizations), as returned by the API."""
    if refresh or not CACHE_PATH.exists():
        CACHE_PATH.parent.mkdir(exist_ok=True)
        print(f"Downloading {API_URL}")
        # The API rejects the default user agent of urllib (403 Forbidden).
        request = urllib.request.Request(
            API_URL, headers={"User-Agent": "nobel-laureates-data-script/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        CACHE_PATH.write_bytes(content)
    with open(CACHE_PATH, encoding="utf-8") as f:
        response = json.load(f)
    laureates = response["laureates"]
    if len(laureates) != response["meta"]["count"]:
        raise RuntimeError("The API did not return all laureates.")
    return laureates


def count_by_birth_country(laureates: list[dict]) -> pd.DataFrame:
    """Number of laureates born in each of today's countries.

    Args:
        laureates: Laureates in the format of the API.

    Returns:
        Columns iso3 (empty for countries that are not on the map of Europe),
        country and laureates, by decreasing count.

    Raises:
        RuntimeError: If a European country has no known ISO3 code, which
            would silently drop its laureates from the map.
    """
    counts: Counter[str] = Counter()
    for laureate in laureates:
        place = laureate.get("birth", {}).get("place", {})
        name: str | None = place.get("countryNow", {}).get("en")
        if name is None:
            continue
        country: str = PART_OF.get(name, name)
        if (
            place.get("continent", {}).get("en") == "Europe"
            and country not in ISO3
            and country not in NOT_ON_MAP
        ):
            raise RuntimeError(f"Unknown European country: {country}")
        counts[country] += 1
    return pd.DataFrame(
        [(ISO3.get(country, ""), country, n) for country, n in counts.most_common()],
        columns=["iso3", "country", "laureates"],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Count Nobel Prize laureates per country of birth."
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Download again, ignoring the cache."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    laureates = load_laureates(args.refresh)
    table = count_by_birth_country(laureates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    n_counted = table["laureates"].sum()
    print(f"Wrote {len(table)} countries to {args.output}")
    print(f"{n_counted} laureates, {len(laureates) - n_counted} without a country")
    on_map = table.loc[table["iso3"] != "", "laureates"].sum()
    print(f"{on_map} born in a country on the map of Europe")


if __name__ == "__main__":
    main()
