"""Tests of scripts/transit_travel_times.py on a small synthetic GTFS feed."""

import argparse
import datetime
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "transit_travel_times.py"
_spec = importlib.util.spec_from_file_location("transit_travel_times", _SCRIPT)
assert _spec is not None and _spec.loader is not None
tt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tt)


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _write_feed(path: Path) -> Path:
    """A metro line A-B-C every 10 min, a rail line C-D every 20 min, a bus.

    Both lines stop at parent station PC (platforms C1, C2). Stations are
    0.01° of longitude (~730 m) apart, beyond the walking radius.
    """
    stops = pd.DataFrame(
        [
            ("A", "A", 2.30, 48.85, "", ""),
            ("B", "B", 2.31, 48.85, "", ""),
            ("PC", "C", 2.32, 48.85, "1", ""),
            ("C1", "C", 2.32, 48.85, "0", "PC"),
            ("C2", "C", 2.3201, 48.85, "0", "PC"),
            ("D", "D", 2.33, 48.85, "", ""),
            ("X", "Bus stop", 2.35, 48.85, "", ""),
        ],
        columns=[
            "stop_id",
            "stop_name",
            "stop_lon",
            "stop_lat",
            "location_type",
            "parent_station",
        ],
    )
    routes = pd.DataFrame(
        [
            ("M1", "1", "", "1", "FFCD00"),
            ("R", "", "Rail", "2", ""),
            ("BUS", "9", "", "3", ""),
        ],
        columns=[
            "route_id",
            "route_short_name",
            "route_long_name",
            "route_type",
            "route_color",
        ],
    )
    calendar = pd.DataFrame(
        [("WK", 1, 1, 1, 1, 1, 0, 0, "20260101", "20271231")],
        columns=[
            "service_id",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            "start_date",
            "end_date",
        ],
    )
    trips, stop_times = [], []

    def add_trip(trip_id, route_id, start, legs):
        trips.append((route_id, "WK", trip_id, "0"))
        t = start
        for seq, (stop, duration) in enumerate(legs):
            stop_times.append((trip_id, _hms(t), _hms(t), stop, seq))
            t += duration

    eight = 8 * 3600
    for k in range(6):  # metro 08:00 ... 08:50
        add_trip(f"m{k}", "M1", eight + 600 * k, [("A", 120), ("B", 180), ("C1", 0)])
    for k in range(3):  # rail 08:05, 08:25, 08:45
        add_trip(f"r{k}", "R", eight + 300 + 1200 * k, [("C2", 300), ("D", 0)])
    add_trip("b0", "BUS", eight, [("D", 60), ("X", 0)])

    tables = {
        "stops": stops,
        "routes": routes,
        "calendar": calendar,
        "trips": pd.DataFrame(
            trips, columns=["route_id", "service_id", "trip_id", "direction_id"]
        ),
        "stop_times": pd.DataFrame(
            stop_times,
            columns=[
                "trip_id",
                "arrival_time",
                "departure_time",
                "stop_id",
                "stop_sequence",
            ],
        ),
    }
    with zipfile.ZipFile(path, "w") as z:
        for name, table in tables.items():
            z.writestr(f"{name}.txt", table.to_csv(index=False))
    return path


def _args(feed: Path, output_dir: Path, **overrides) -> argparse.Namespace:
    values = dict(
        feed=str(feed),
        modes="metro,rail",
        date="20261215",
        window="08:00-09:00",
        transfer_time=180.0,
        merge_radius=300.0,
        walk_radius=500.0,
        walk_speed=1.2,
        walk_detour=1.3,
        name="test",
        output_dir=output_dir,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_build_end_to_end(tmp_path):
    feed = _write_feed(tmp_path / "feed.zip")
    tt.build(_args(feed, tmp_path / "out"))

    stations = pd.read_csv(tmp_path / "out" / "test_stations.csv")
    minutes = np.load(tmp_path / "out" / "test_travel_times.npy")
    network = json.loads((tmp_path / "out" / "test_network.json").read_text("utf-8"))

    # Bus-only stop dropped, platforms C1 / C2 merged into their parent.
    assert list(stations["name"]) == ["A", "B", "C", "D"]
    assert stations.loc[2, "station_id"] == "PC"
    assert stations.loc[2, "modes"] == "metro|rail"
    i = {name: k for k, name in enumerate(stations["name"])}

    # Metro: 10 min headway -> 5 min wait; rail: 20 min headway -> 10 min.
    assert minutes[i["A"], i["B"]] == pytest.approx(5 + 2, abs=1e-3)
    assert minutes[i["A"], i["C"]] == pytest.approx(5 + 5, abs=1e-3)
    # Change at C: 3 min transfer, 10 min wait, 5 min ride.
    assert minutes[i["A"], i["D"]] == pytest.approx(10 + 3 + 10 + 5, abs=1e-3)
    # One-directional lines: no way back.
    assert np.isnan(minutes[i["D"], i["A"]])
    assert np.all(np.diag(minutes) == 0)

    routes = {r["route_id"]: r for r in network["routes"]}
    assert set(routes) == {"M1", "R"}
    assert routes["M1"]["color"] == "#FFCD00"
    assert routes["R"]["name"] == "Rail"
    assert routes["M1"]["edges"] == [[i["A"], i["B"]], [i["B"], i["C"]]]
    assert network["date"] == "2026-12-15"


def test_build_without_service(tmp_path):
    feed = _write_feed(tmp_path / "feed.zip")
    with pytest.raises(SystemExit):
        tt.build(_args(feed, tmp_path / "out", date="20261219"))  # Saturday


def test_route_mode():
    assert tt.route_mode(1) == "metro"
    assert tt.route_mode(401) == "metro"
    assert tt.route_mode(109) == "rail"
    assert tt.route_mode(900) == "tram"
    assert tt.route_mode(3) == "bus"
    assert tt.route_mode(1700) is None


def test_parse_times():
    seconds = tt.parse_times(pd.Series(["08:00:30", " 25:01:00", ""]))
    assert seconds.iloc[0] == 8 * 3600 + 30
    assert seconds.iloc[1] == 25 * 3600 + 60
    assert np.isnan(seconds.iloc[2])
    assert tt.parse_window("07:30-09:00") == (7.5 * 3600, 9 * 3600)
    with pytest.raises(ValueError):
        tt.parse_window("09:00-08:00")


def test_active_services_and_choose_date():
    calendar = pd.DataFrame(
        {
            "service_id": ["WK", "SA"],
            **{
                day: ["1", "0"]
                for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]
            },
            "saturday": ["0", "1"],
            "sunday": ["0", "0"],
            "start_date": ["20260101", "20260101"],
            "end_date": ["20261231", "20261231"],
        }
    )
    calendar_dates = pd.DataFrame(
        {
            "service_id": ["WK", "XMAS"],
            "date": ["20261208", "20261208"],
            "exception_type": ["2", "1"],
        }
    )
    tuesday = datetime.date(2026, 12, 8)
    assert tt.active_services(calendar, calendar_dates, tuesday) == {"XMAS"}
    assert tt.active_services(calendar, None, tuesday) == {"WK"}
    assert tt.active_services(calendar, None, datetime.date(2026, 12, 12)) == {"SA"}
    assert tt.active_services(None, calendar_dates, tuesday) == {"XMAS"}

    # The Tuesday of Dec 8 has fewer trips (only XMAS), so the next one wins.
    trips = pd.DataFrame({"service_id": ["WK", "WK", "XMAS"]})
    chosen = tt.choose_date(calendar, calendar_dates, trips, datetime.date(2026, 12, 7))
    assert chosen == datetime.date(2026, 12, 15)
    # A feed that ended before today: Tuesdays from its start.
    chosen = tt.choose_date(calendar, None, trips, datetime.date(2030, 1, 1))
    assert chosen == datetime.date(2026, 1, 6)


def test_assign_stations_merges_same_name_nearby():
    stops = pd.DataFrame(
        {
            "stop_id": ["m", "r", "far", "other"],
            "stop_name": ["Gare", "Gare", "Gare", "Quai"],
            "stop_lon": ["2.3700", "2.3720", "2.4500", "2.3701"],
            "stop_lat": ["48.8440", "48.8440", "48.8440", "48.8440"],
        }
    )
    stations, stop_station = tt.assign_stations(
        stops, {"m", "r", "far", "other"}, 300.0
    )
    # m and r are ~150 m apart: merged; far (6 km) and other (other name): not.
    assert stop_station["m"] == stop_station["r"]
    assert len(set(stop_station)) == 3
    merged = stations.loc[stop_station["m"]]
    assert merged["station_id"] == "m|r"
    assert merged["lon"] == pytest.approx(2.371)


def test_build_graph_walking():
    # Station 2 is 100 m from station 1, served by no line.
    xy = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 100.0]])
    segments = pd.DataFrame(
        {
            "line": ["L/0"] * 2,
            "u": [0, 0],
            "v": [1, 1],
            "departure": [0, 1800],
            "duration": [100, 140],
        }
    )
    graph = tt.build_graph(
        segments,
        xy,
        (0.0, 3600.0),
        transfer_time=60.0,
        walk_radius=150.0,
        walk_speed=1.0,
        walk_detour=1.5,
    )
    seconds = tt.travel_time_matrix(graph, 3) * 60
    wait, ride = 3600 / 2 / 2, 120
    assert seconds[0, 1] == pytest.approx(wait + ride, abs=0.01)
    # Leaving the train costs the transfer time before walking on.
    assert seconds[0, 2] == pytest.approx(wait + ride + 60 + 150, abs=0.01)
    assert seconds[2, 1] == pytest.approx(150, abs=0.01)
    assert np.isnan(seconds[1, 0])


def test_search_catalog_matches_words_and_ranks():
    catalog = pd.DataFrame(
        {
            "id": ["parish", "old", "bus", "idfm"],
            "location.municipality": ["Terrebonne Parish", "Paris", "", "Paris"],
            "location.subdivision_name": ["Louisiana", "", "Paris", "Ile-de-France"],
            "location.country_code": ["US", "FR", "FR", "FR"],
            "provider": ["Good Earth", "Old", "Bus Paris Express", "IDFM"],
            "name": ["", "", "", ""],
            "status": ["active", "deprecated", "active", "active"],
            "is_official": ["True", "True", "False", "True"],
        }
    )
    found = tt.search_catalog(catalog, "paris")
    assert list(found["id"]) == ["idfm", "bus", "old"]


def _trip_segments(route_id, trip_id, stations):
    return [
        {"trip_id": trip_id, "route_id": route_id, "u": a, "v": b, "departure": k}
        for k, (a, b) in enumerate(zip(stations[:-1], stations[1:]))
    ]


def test_drawn_edges_skip_express_shortcuts_but_keep_loops():
    segments = pd.DataFrame(
        _trip_segments("R", "local", [0, 1, 2, 3])
        + _trip_segments("R", "express", [0, 3])  # skips 1 and 2
        + _trip_segments("R", "semi", [3, 1, 0])  # skips 2, reverse direction
        + _trip_segments("R", "branch", [0, 1, 4])  # a branch
        + _trip_segments("L", "loop", [5, 6, 7, 5])
        + _trip_segments("X", "other", [0, 3])  # another route: not a shortcut
    )
    edges = tt.drawn_edges(segments)
    by_route = {
        route: [tuple(e) for e in group[["u", "v"]].to_numpy()]
        for route, group in edges.groupby("route_id")
    }
    assert by_route["R"] == [(0, 1), (1, 2), (1, 4), (2, 3)]
    assert by_route["L"] == [(5, 6), (5, 7), (6, 7)]
    assert by_route["X"] == [(0, 3)]
