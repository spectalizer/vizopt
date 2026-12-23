"""Write the input data of population cartograms of Europe to files.

The data comes from vizopt.datasets.europe_population, which documents the
sources. Downloads are cached in downloads/ (gitignored). Writes two files (also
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
from pathlib import Path

from vizopt.datasets import europe_population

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

    data = europe_population(args.year, cache_dir=CACHE_DIR)
    table = data.table
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} countries ({args.year}) to {args.output}")
    print(f"Total population: {table['population'].sum() / 1e6:.1f} million")

    outlines_path = args.output.with_name("europe_outlines.json")
    with open(outlines_path, "w", encoding="utf-8") as f:
        json.dump({"crs": data.crs, "year": data.year, "regions": data.outlines}, f)
    print(f"Wrote {len(data.outlines)} region outlines to {outlines_path}")


if __name__ == "__main__":
    main()
