"""Tests of scripts/nobel_laureates_data.py on hand-written API records."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "nobel_laureates_data.py"
_spec = importlib.util.spec_from_file_location("nobel_laureates_data", _SCRIPT)
assert _spec is not None and _spec.loader is not None
nobel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nobel)


def _born_in(country, continent="Europe"):
    place = {"countryNow": {"en": country}, "continent": {"en": continent}}
    return {"birth": {"place": place}}


def test_counts_people_by_todays_country():
    table = nobel.count_by_birth_country(
        [
            _born_in("Scotland"),
            _born_in("United Kingdom"),
            _born_in("the Netherlands"),
            _born_in("Japan", "Asia"),
            _born_in("Russia"),
            {"orgName": {"en": "An organization"}},
            {"birth": {"date": "1948-00-00"}},
        ]
    )
    rows = set(table.itertuples(index=False, name=None))
    assert rows == {
        ("GBR", "United Kingdom", 2),
        ("NLD", "the Netherlands", 1),
        ("", "Japan", 1),
        ("", "Russia", 1),
    }


def test_unknown_european_country_raises():
    with pytest.raises(RuntimeError, match="Atlantis"):
        nobel.count_by_birth_country([_born_in("Atlantis")])
