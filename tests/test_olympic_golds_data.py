"""Tests of scripts/olympic_golds_data.py on small hand-written tables."""

import importlib.util
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "olympic_golds_data.py"
_spec = importlib.util.spec_from_file_location("olympic_golds_data", _SCRIPT)
assert _spec is not None and _spec.loader is not None
olympics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(olympics)


def test_medal_tables_are_summed_from_start_year():
    text = "{{Medals table\n | gold_NOR = 4 | silver_NOR = 9\n|gold_GER=2|gold_ITA = 0"
    tables = {olympics._title(*games): text for games in olympics.GAMES}
    golds = olympics.golds_by_noc(tables, start_year=2022)
    assert +golds == Counter(NOR=12, GER=6)  # 2022 and 2026 Winter, 2024 Summer


def test_missing_medal_table_raises():
    with pytest.raises(RuntimeError, match="2024 Summer"):
        olympics.golds_by_noc({}, start_year=2024)


def _winners(rows):
    table = pd.DataFrame(
        rows, columns=["event", "team", "athlete_id", "born_country"]
    ).astype({"team": object, "born_country": object})
    return table.assign(year=1980, type="Summer", discipline="x", noc="URS")


def test_golds_are_split_by_birthplace():
    births, n_unknown = olympics.split_by_birthplace(
        _winners(
            [
                ("relay", "Soviet Union", 1, "UKR"),
                ("relay", "Soviet Union", 2, "UKR"),
                ("relay", "Soviet Union", 3, "UKR"),
                ("relay", "Soviet Union", 4, "RUS"),
                ("relay", "Soviet Union", 5, None),
                # Shared first place: a gold each.
                ("horizontal bar", None, 6, "RUS"),
                ("horizontal bar", None, 7, "KAZ"),
                ("javelin", None, 8, None),
            ]
        )
    )
    assert births.to_dict() == pytest.approx({"UKR": 0.75, "RUS": 1.25, "KAZ": 1})
    assert n_unknown == 1


def test_table_uses_present_day_countries():
    golds = Counter(GER=3, GDR=2, FRG=1, EUA=1, KOS=1, SRB=2, URS=50, ITA=4, ISL=0)
    table = olympics.build_table(golds, pd.Series({"UKR": 1.6, "SLO": 0.4}))
    assert dict(zip(table["iso3"], table["golds"])) == {
        "DEU": 7,
        "ITA": 4,
        "SRB": 2,
        "UKR": 2,
        "XKX": 1,
    }
