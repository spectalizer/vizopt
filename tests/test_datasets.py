"""Tests of vizopt.datasets on small hand-written source files (no network)."""

import gzip
import io
import json
import urllib.request

import pytest

from vizopt.datasets import _download, europe, europe_population

_ISO3 = [code for codes in europe._COUNTRIES.values() for code in codes]
_WPP_COLUMNS = "ISO3_code,Location,LocTypeName,Variant,Time,PopTotal"


def _square(x, y, size=0.1):
    """A clockwise square with its lower left corner at (x, y)."""
    return [[[x, y], [x, y + size], [x + size, y + size], [x + size, y], [x, y]]]


def _feature(code, *polygons):
    x, y = polygons[0][0][0]
    return {
        "properties": {
            "ADM0_A3": code,
            "ISO_A2_EH": code[:2],
            "NAME_EN": code,
            "LABEL_X": x + 0.05,
            "LABEL_Y": y + 0.05,
        },
        "geometry": {"type": "MultiPolygon", "coordinates": list(polygons)},
    }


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

    features = []
    for i, code in enumerate(_ISO3):
        polygons = [_square(i * 0.5, 50)]
        if code == "FRA":
            polygons.append(_square(-53, 4))  # overseas
        if code in europe._REASSIGNED:
            source, (x, y) = europe._REASSIGNED[code]
            polygons = [_square(x - 0.05, y - 0.15)]  # just south of the area
            features.append(_feature(source, _square(x - 0.05, y - 0.05)))
        features.append(_feature("KOS" if code == "XKX" else code, *polygons))
    for feature in features:  # neighbors have identical vertices
        for polygon in feature["geometry"]["coordinates"]:
            polygon[0] = [[round(x, 6), round(y, 6)] for x, y in polygon[0]]
    name = europe._COUNTRIES_URL.rsplit("/", 1)[-1]
    (tmp_path / name).write_text(json.dumps({"features": features}), encoding="utf-8")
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
    assert [r["iso3"] for r in data.outlines] == _ISO3
    regions = {r["iso3"]: r for r in data.outlines}
    assert len(regions["FRA"]["polygons"]) == 1  # overseas part dropped
    assert json.loads(json.dumps(data.outlines)) == data.outlines
    for code in europe._REASSIGNED:  # two squares joined into one outline
        ((ring,),) = regions[code]["polygons"]
        assert ring[0] == ring[-1]
        assert len(ring) == 7


def test_merge_rings_needs_a_shared_border():
    with pytest.raises(RuntimeError, match="share"):
        europe._merge_rings(_square(0, 0)[0], _square(5, 5)[0])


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

    def urlopen(request, timeout):
        calls.append(request)
        return _Response(b"abc", 3)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(_download, "user_cache_dir", lambda: tmp_path / "new" / "dir")
    path = _download.download("https://example.com/data/file.csv")
    assert path == tmp_path / "new" / "dir" / "file.csv"
    assert path.read_bytes() == b"abc"
    assert _download.download("https://example.com/data/file.csv") == path
    (request,) = calls
    assert request.full_url == "https://example.com/data/file.csv"
    assert request.get_header("User-agent") == "vizopt"


def test_incomplete_download_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout: _Response(b"ab", 3)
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
