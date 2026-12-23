"""Count Olympic gold medals per country, for cartograms.

Covers the Summer and Winter Games from a start year (default 1960) on, and
counts one gold per event won, also for teams, as medal tables do. Sources:

- Medal tables of the English Wikipedia (CC BY-SA), which include later
  disqualifications: golds per National Olympic Committee (NOC).
- For teams of dissolved countries (DISSOLVED), the winners and their
  birthplaces, from Olympedia via github.com/KeithGalli/Olympics-Dataset.

Golds are attributed to today's countries:

- Teams of East, West and united Germany all count for Germany.
- Every gold of a dissolved country is split evenly between its winners, and
  each share goes to the country that the winner's birthplace belongs to today.
  Totals are rounded. Golds none of whose winners has a known birthplace are
  left out.
- Kosovo counts for Serbia, as in the outlines of europe_population_data.py.

Downloads are cached in downloads/ (gitignored); use --refresh to get the
latest medal tables. Writes olympic_golds.csv (also gitignored), with columns
iso3 and golds. Countries outside the map of Europe are included, but
identified by their NOC code where that differs from the ISO3 code.

Usage:
    uv run python scripts/olympic_golds_data.py [--start-year 1960] [--refresh]
"""

import argparse
import json
import re
import urllib.parse
import urllib.request
from collections import Counter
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
    / "olympic_golds.csv"
)

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
OLYMPEDIA_URL = (
    "https://raw.githubusercontent.com/KeithGalli/Olympics-Dataset/master/clean-data/"
)

GAMES = [(year, "Summer") for year in range(1960, 2025, 4)] + [
    (year, "Winter") for year in [*range(1960, 1993, 4), *range(1994, 2027, 4)]
]

# Soviet Union, Unified Team of 1992, Czechoslovakia, Yugoslavia (also after
# 1992), Serbia and Montenegro.
DISSOLVED = {"URS", "EUN", "TCH", "YUG", "SCG"}

# NOC code -> ISO3 code, for European countries where they differ.
ISO3 = {
    "BUL": "BGR", "CRO": "HRV", "DEN": "DNK", "EUA": "DEU", "FRG": "DEU",
    "GDR": "DEU", "GER": "DEU", "GRE": "GRC", "KOS": "SRB", "LAT": "LVA",
    "MON": "MCO", "NED": "NLD", "POR": "PRT", "SLO": "SVN", "SUI": "CHE",
}  # fmt: skip


def load_medal_tables(refresh: bool = False) -> dict[str, str]:
    """Wikitext of the medal table article of every edition in GAMES, by title."""
    path = CACHE_DIR / "olympic_medal_tables.json"
    if refresh or not path.exists():
        print("Downloading medal tables from Wikipedia")
        titles = [_title(*games) for games in GAMES]
        texts = {}
        for i in range(0, len(titles), 20):
            query = urllib.parse.urlencode(
                {
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "titles": "|".join(titles[i : i + 20]),
                    "format": "json",
                    "formatversion": 2,
                }
            )
            request = urllib.request.Request(
                f"{WIKIPEDIA_API}?{query}",
                headers={"User-Agent": "olympic-golds-data-script/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                pages = json.load(response)["query"]["pages"]
            for page in pages:
                if "revisions" in page:
                    content = page["revisions"][0]["slots"]["main"]["content"]
                    texts[page["title"]] = content
        CACHE_DIR.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(texts, f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _title(year: int, season: str) -> str:
    return f"{year} {season} Olympics medal table"


def golds_by_noc(tables: dict[str, str], start_year: int) -> Counter[str]:
    """Total golds per NOC code since a year.

    Args:
        tables: Wikitext by article title, as from load_medal_tables. Golds are
            the gold_XXX parameters of the "Medals table" template.
        start_year: First year to include.

    Raises:
        RuntimeError: If an edition has no article or no golds in it.
    """
    golds: Counter[str] = Counter()
    for year, season in GAMES:
        if year < start_year:
            continue
        found = re.findall(
            r"\|\s*gold_([A-Z]{3})\s*=\s*(\d+)", tables.get(_title(year, season), "")
        )
        if not any(int(n) for _, n in found):
            raise RuntimeError(f"No golds found for the {year} {season} Olympics.")
        for noc, n in found:
            golds[noc] += int(n)
    return golds


def load_dissolved_winners(start_year: int) -> pd.DataFrame:
    """Gold medalists of dissolved countries, one row per person and event.

    Returns:
        Columns of Olympedia's results, plus born_country (NOC code of today's
        country, possibly missing).
    """
    paths = []
    for name in ("results.csv", "bios.csv"):
        path = CACHE_DIR / f"olympedia_{name}"
        if not path.exists():
            print(f"Downloading {OLYMPEDIA_URL}{name}")
            CACHE_DIR.mkdir(exist_ok=True)
            urllib.request.urlretrieve(OLYMPEDIA_URL + name, path)
        paths.append(path)
    results, bios = map(pd.read_csv, paths)
    results = results[
        (results["year"] >= start_year)
        & (results["medal"] == "Gold")
        & results["noc"].isin(DISSOLVED)
    ]
    return results.merge(
        bios[["athlete_id", "born_country"]], on="athlete_id", how="left"
    )


def split_by_birthplace(winners: pd.DataFrame) -> tuple[pd.Series, int]:
    """Split each gold evenly between its winners' countries of birth.

    Args:
        winners: One row per person and event, with columns year, type,
            discipline, event, noc, team (missing in individual events, where
            several people of a country can share first place and get a gold
            each), athlete_id and born_country. Winners without a known
            birthplace do not count, unless nobody has one.

    Returns:
        Golds (fractional) per NOC code of birth, and the number of golds left
        out because no winner has a known birthplace.
    """
    alone = winners["athlete_id"].where(winners["team"].isna(), -1)
    golds = winners.groupby(
        ["year", "type", "discipline", "event", "noc", alone.rename("alone")]
    )
    shares = golds["born_country"].value_counts(normalize=True)
    return (
        shares.groupby("born_country").sum(),
        int((golds["born_country"].count() == 0).sum()),
    )


def build_table(golds: Counter[str], births: pd.Series) -> pd.DataFrame:
    """Golds per present-day country.

    Args:
        golds: Golds per NOC; those of DISSOLVED countries are ignored.
        births: Golds of dissolved countries per NOC code of birth.

    Returns:
        Columns iso3 and golds (rounded), by decreasing count, without zeros.
    """
    totals: Counter[str] = Counter()
    for noc, n in [*golds.items(), *births.items()]:
        if noc not in DISSOLVED:
            totals[ISO3.get(str(noc), str(noc))] += n
    rows = [(iso3, round(n)) for iso3, n in totals.most_common() if round(n) > 0]
    return pd.DataFrame(rows, columns=["iso3", "golds"])


def main():
    parser = argparse.ArgumentParser(
        description="Count Olympic gold medals per present-day country."
    )
    parser.add_argument("--start-year", type=int, default=1960)
    parser.add_argument(
        "--refresh", action="store_true", help="Download the medal tables again."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.start_year < GAMES[0][0]:
        parser.error(f"--start-year must be at least {GAMES[0][0]}")

    golds = golds_by_noc(load_medal_tables(args.refresh), args.start_year)
    births, n_unknown = split_by_birthplace(load_dissolved_winners(args.start_year))
    table = build_table(golds, births)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} countries to {args.output}")
    print(
        f"Dissolved countries: {sum(golds[noc] for noc in DISSOLVED)} golds in the "
        f"medal tables, {births.sum():.0f} attributed by birthplace, {n_unknown} "
        "left out (no known birthplace)"
    )


if __name__ == "__main__":
    main()
