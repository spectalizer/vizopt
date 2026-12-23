"""Tests of vizopt.datasets on small hand-written source files (no network)."""

import gzip
import io
import json
import urllib.request

import pytest

from vizopt.datasets import _download, europe, europe_population

_ISO3 = [code for codes in europe._COUNTRIES.values() for code in codes]
_WPP_COLUMNS = "ISO3_code,Location,LocTypeName,Variant,Time,PopTotal"


def _square(x, y, size=1e4):
    ring = [[x, y], [x, y + size], [x + size, y + size], [x + size, y], [x, y]]
    return [[[a + 0.4, b + 0.4] for a, b in ring]]


def _write_features(path, features):
    path.write_text(json.dumps({"features": features}), encoding="utf-8")


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """A cache holding all source files; any download fails."""

    def no_network(*args, **kwargs):
        raise AssertionError("unexpected download")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    rows = [_WPP_COLUMNS]
    for i, code in enumerate(_ISO3):
        rows.append(f"{code},{code} (UN),Country/Area,Medium,2025,{i + 1}.5")
        rows.append(f"{code},{code} (UN),Country/Area,High,2025,999")
        rows.append(f"{code},{code} (UN),Country/Area,Medium,2024,888")
    wpp_name = europe._WPP_URL.rsplit("/", 1)[-1]
    with gzip.open(tmp_path / wpp_name, "wt", encoding="utf-8") as f:
        f.write("\n".join(rows))

    labels, outlines = [], []
    for i, code in enumerate(_ISO3):
        if code == "XKX":  # missing from GISCO
            continue
        x, y = 3e6 + i * 5e4, 2e6
        properties = {"ISO3_CODE": code, "CNTR_ID": code[:2], "NAME_ENGL": code}
        labels.append(
            {
                "properties": properties,
                "geometry": {"type": "Point", "coordinates": [x, y]},
            }
        )
        geometry = {"type": "Polygon", "coordinates": _square(x, y)}
        if code == "FRA":  # with a part overseas
            geometry = {
                "type": "MultiPolygon",
                "coordinates": [_square(x, y), _square(9e6, -2e6)],
            }
        outlines.append({"properties": properties, "geometry": geometry})
    _write_features(tmp_path / europe._GISCO_LABELS_URL.rsplit("/", 1)[-1], labels)
    _write_features(tmp_path / europe._GISCO_OUTLINES_URL.rsplit("/", 1)[-1], outlines)
    return tmp_path


def test_europe_population_table(cache_dir):
    data = europe_population(2025, cache_dir=cache_dir)
    assert (data.year, data.crs) == (2025, "EPSG:3035")
    assert data.table["iso3"].tolist() == _ISO3
    # Thousands in the source, medium variant of the requested year only.
    assert data.table["population"].tolist() == [
        1000 * i + 1500 for i in range(len(_ISO3))
    ]
    assert not data.table.isna().any().any()


def test_europe_population_outlines(cache_dir):
    data = europe_population(2025, cache_dir=cache_dir)
    regions = {r["iso3"]: r for r in data.outlines}
    population = data.table.set_index("iso3")["population"]
    assert set(regions) == set(_ISO3) - {"XKX"}
    assert regions["SRB"]["name"] == "Serbia (incl. Kosovo)"
    assert regions["SRB"]["population"] == population["SRB"] + population["XKX"]
    assert len(regions["FRA"]["polygons"]) == 1  # overseas part dropped
    assert json.loads(json.dumps(data.outlines)) == data.outlines


def test_europe_population_unknown_year(cache_dir):
    with pytest.raises(ValueError, match="1900.*2024 to 2025"):
        europe_population(1900, cache_dir=cache_dir)


def test_laea_europe():
    # Projection center, and the worked example of IOGP Guidance Note 7-2.
    assert europe._laea_europe(10, 52) == pytest.approx((4321000, 3210000))
    assert europe._laea_europe(5, 50) == pytest.approx((3962799.45, 2999718.85))


class _Response(io.BytesIO):
    """A response body with headers."""

    def __init__(self, content, length):
        super().__init__(content)
        self.headers = {"Content-Length": str(length)}


def test_download_is_cached(tmp_path, monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return _Response(b"abc", 3)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(_download, "user_cache_dir", lambda: tmp_path / "new" / "dir")
    path = _download.download("https://example.com/data/file.csv")
    assert path == tmp_path / "new" / "dir" / "file.csv"
    assert path.read_bytes() == b"abc"
    assert _download.download("https://example.com/data/file.csv") == path
    assert len(calls) == 1


def test_incomplete_download_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout: _Response(b"ab", 3)
    )
    with pytest.raises(OSError, match="Incomplete"):
        _download.download("https://example.com/file.csv", tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("platform", "variable", "parts"),
    [
        ("win32", "LOCALAPPDATA", ("vizopt", "Cache")),
        ("linux", "XDG_CACHE_HOME", ("vizopt",)),
    ],
)
def test_user_cache_dir(tmp_path, monkeypatch, platform, variable, parts):
    monkeypatch.setattr(_download.sys, "platform", platform)
    monkeypatch.setenv(variable, str(tmp_path))
    assert _download.user_cache_dir() == tmp_path.joinpath(*parts)
