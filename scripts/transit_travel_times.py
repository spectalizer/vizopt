"""Build station-to-station transit travel times for travel time cartograms.

Works for any city with a GTFS feed. Feeds are looked up in the Mobility
Database catalog (https://files.mobilitydatabase.org/feeds_v2.csv, no account
needed) by id, or given as a URL or a local zip file. The default feed is
Île-de-France Mobilités (Paris and its region).

Travel times are modeled on a weekday time window (default 08:00-09:00) from
the timetable of the selected modes (default metro and rail, i.e. metro, RER
and trains in Paris):

- Stations: platforms are grouped by their parent station, and stations with
  the same name within --merge-radius are merged (some feeds have separate
  parent stations per mode, e.g. metro and RER "Gare de Lyon").
- Riding: the median time between consecutive stops of the trips of a line
  (route and direction) leaving within the window.
- Waiting: boarding a line costs half its headway at that station within the
  window (the window length divided by the number of departures).
- Changing lines costs --transfer-time on top of the wait; the origin station
  does not pay it.
- Walking between stations closer than --walk-radius, at --walk-speed along a
  path --walk-detour times longer than the straight line.

This is a frequency-based approximation (no timetable-exact connections), as
is usual for maps of a network's typical travel times.

Downloads are cached in downloads/gtfs/ (gitignored). Writes three files
(also gitignored) named after --name into --output-dir:

- <name>_stations.csv: one row per station, in the row / column order of the
  matrix, with columns station_id, name, lon, lat, x, y, modes, lines. x and
  y are meters in a local equirectangular projection centered on the
  stations (accurate for an area the size of a city or region).
- <name>_travel_times.npy: float32 matrix of travel times in minutes, row =
  origin, column = destination, NaN where unreachable.
- <name>_network.json: {"feed", "date", "window", "parameters",
  "projection_origin": [lon, lat], "routes": [{"route_id", "name", "mode",
  "color", "edges": [[i, j], ...]}]}, with edges between neighboring
  stations as station indices, for drawing the network (express trips add
  ride times to the matrix, but no shortcut edges here).

Usage:
    uv run python scripts/transit_travel_times.py --search paris
    uv run python scripts/transit_travel_times.py [--feed tdg-80921]
        [--modes metro,rail] [--date 20261215] [--window 08:00-09:00]
        [--name paris]
"""

import argparse
import datetime
import hashlib
import io
import json
import math
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import KDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "downloads" / "gtfs"
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "notebooks" / "experiments" / "cartograms" / "data" / "transit"
)

CATALOG_URL = "https://files.mobilitydatabase.org/feeds_v2.csv"
DEFAULT_FEED = "tdg-80921"  # Île-de-France Mobilités, all networks
USER_AGENT = "vizopt-data-script"

EARTH_RADIUS = 6371008.8  # meters

# Modes and their GTFS route types: basic codes and extended (HVT) ranges.
MODES = {
    "tram": ({0}, range(900, 1000)),
    "metro": ({1}, range(400, 500)),
    "rail": ({2}, range(100, 200)),
    "bus": ({3, 11}, range(700, 900)),
    "ferry": ({4}, range(1000, 1300)),
    "cable": ({5, 6}, range(1300, 1400)),
    "funicular": ({7}, range(1400, 1500)),
}

# Weights of the cheapest edges, so that sparse matrices keep them as edges.
_MIN_WEIGHT = 1e-3


def route_mode(route_type: int) -> str | None:
    """Mode name of a GTFS route type (basic or extended), None if unknown."""
    for mode, (basic, extended) in MODES.items():
        if route_type in basic or route_type in extended:
            return mode
    return None


def parse_times(values: pd.Series) -> pd.Series:
    """GTFS times ("H:MM:SS", hours may exceed 24) to seconds, NaN if blank."""
    parts = values.str.strip().str.split(":", expand=True)
    if parts.shape[1] != 3:
        return pd.Series(np.nan, index=values.index)
    hours, minutes, seconds = (
        pd.to_numeric(parts[k], errors="coerce") for k in range(3)
    )
    return hours * 3600 + minutes * 60 + seconds


def parse_window(text: str) -> tuple[float, float]:
    """A time window "HH:MM-HH:MM" in seconds since midnight."""
    start, end = text.split("-")
    t0, t1 = (
        float(parse_times(pd.Series([t.strip() + ":00"])).iloc[0]) for t in (start, end)
    )
    if not t1 > t0:
        raise ValueError(f"Empty time window: {text}")
    return t0, t1


def active_services(
    calendar: pd.DataFrame | None,
    calendar_dates: pd.DataFrame | None,
    date: datetime.date,
) -> set[str]:
    """Service ids running on a date, from calendar.txt and calendar_dates.txt.

    Args:
        calendar: calendar.txt (all columns as strings), or None if absent.
        calendar_dates: calendar_dates.txt (all columns as strings), or None.
        date: The service day.

    Returns:
        The active service ids.
    """
    day = date.strftime("%Y%m%d")
    services: set[str] = set()
    if calendar is not None and len(calendar):
        weekday = date.strftime("%A").lower()
        running = (
            (calendar[weekday].astype(int) == 1)
            & (calendar["start_date"] <= day)
            & (calendar["end_date"] >= day)
        )
        services |= set(calendar.loc[running, "service_id"])
    if calendar_dates is not None and len(calendar_dates):
        on_day = calendar_dates[calendar_dates["date"] == day]
        exception = on_day["exception_type"].astype(int)
        services |= set(on_day.loc[exception == 1, "service_id"])
        services -= set(on_day.loc[exception == 2, "service_id"])
    return services


def feed_date_range(
    calendar: pd.DataFrame | None, calendar_dates: pd.DataFrame | None
) -> tuple[datetime.date, datetime.date]:
    """First and last day covered by a feed's calendars."""
    days: list[str] = []
    if calendar is not None and len(calendar):
        days += [calendar["start_date"].min(), calendar["end_date"].max()]
    if calendar_dates is not None and len(calendar_dates):
        days += [calendar_dates["date"].min(), calendar_dates["date"].max()]
    if not days:
        raise ValueError("The feed has neither calendar.txt nor calendar_dates.txt")
    parse = lambda d: datetime.datetime.strptime(d, "%Y%m%d").date()  # noqa: E731
    return parse(min(days)), parse(max(days))


def choose_date(
    calendar: pd.DataFrame | None,
    calendar_dates: pd.DataFrame | None,
    trips: pd.DataFrame,
    today: datetime.date,
    candidates: int = 8,
) -> datetime.date:
    """A typical weekday: the Tuesday with the most trips among the next ones.

    Considers up to `candidates` Tuesdays of the feed's range, from today on
    (or from the feed's start if it ended before today).

    Args:
        calendar: calendar.txt, or None.
        calendar_dates: calendar_dates.txt, or None.
        trips: The trips to count (with a service_id column).
        today: Reference day.
        candidates: Number of Tuesdays to compare.

    Returns:
        The chosen day.
    """
    first, last = feed_date_range(calendar, calendar_dates)
    start = today if first <= today <= last else first
    start += datetime.timedelta(days=(1 - start.weekday()) % 7)  # Tuesday
    days = [start + datetime.timedelta(weeks=k) for k in range(candidates)]
    days = [d for d in days if d <= last] or [start]
    counts = [
        trips["service_id"].isin(active_services(calendar, calendar_dates, d)).sum()
        for d in days
    ]
    return days[int(np.argmax(counts))]


def project(
    lon: np.ndarray, lat: np.ndarray, origin: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Local equirectangular projection in meters around origin (lon, lat)."""
    lon0, lat0 = origin
    x = EARTH_RADIUS * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0))
    y = EARTH_RADIUS * np.radians(np.asarray(lat) - lat0)
    return x, y


def assign_stations(
    stops: pd.DataFrame, used_stop_ids: set[str], merge_radius: float
) -> tuple[pd.DataFrame, pd.Series]:
    """Group the used stops into stations.

    A stop belongs to its parent station if it has one, else it is its own
    station; then stations with the same name within merge_radius meters of
    each other (single linkage) are merged.

    Args:
        stops: stops.txt (all columns as strings).
        used_stop_ids: Stops served by the selected trips.
        merge_radius: Merge distance of same-name stations, in meters.

    Returns:
        The stations (columns station_id, name, lon, lat; row i is station i)
        and a Series mapping each used stop id to its station index.
    """
    stops = stops.set_index("stop_id", drop=False)
    parent = stops.get("parent_station", pd.Series("", index=stops.index))
    parent = parent.fillna("").str.strip()
    used = stops.loc[sorted(used_stop_ids)]
    root = parent.loc[used.index]
    root = root.where((root != "") & root.isin(stops.index), used.index.to_series())
    roots = stops.loc[root.unique()]
    lon = roots["stop_lon"].astype(float).to_numpy()
    lat = roots["stop_lat"].astype(float).to_numpy()
    names = roots["stop_name"].fillna("").str.strip().to_numpy()

    # Union-find over same-name roots within merge_radius.
    label = np.arange(len(roots))

    def find(i):
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    x, y = project(lon, lat, (float(lon.mean()), float(lat.mean())))
    pairs = KDTree(np.column_stack([x, y])).query_pairs(
        merge_radius, output_type="ndarray"
    )
    for i, j in pairs:
        if names[i] == names[j]:
            label[find(i)] = find(j)
    groups = np.array([find(i) for i in range(len(roots))])
    _, station_of_root = np.unique(groups, return_inverse=True)

    stations = (
        pd.DataFrame(
            {
                "station": station_of_root,
                "station_id": roots["stop_id"].to_numpy(),
                "name": names,
                "lon": lon,
                "lat": lat,
            }
        )
        .groupby("station")
        .agg(
            station_id=("station_id", lambda ids: "|".join(sorted(ids))),
            name=("name", "first"),
            lon=("lon", "mean"),
            lat=("lat", "mean"),
        )
        .reset_index(drop=True)
    )
    root_index = pd.Series(station_of_root, index=roots.index)
    stop_station = pd.Series(root_index.loc[root].to_numpy(), index=used.index)
    return stations, stop_station


def ride_segments(
    stop_times: pd.DataFrame, window: tuple[float, float]
) -> pd.DataFrame:
    """Consecutive stop pairs of trips, leaving within the window.

    Args:
        stop_times: Columns trip_id, line, stop_sequence, station, arrival,
            departure (seconds, NaN if not given).
        window: (start, end) in seconds since midnight.

    Returns:
        One row per segment: trip_id, line, u, v (station indices, u != v),
        departure (from u) and duration in seconds.
    """
    st = stop_times.sort_values(["trip_id", "stop_sequence"])
    st = st[st["arrival"].notna() | st["departure"].notna()]
    departure = st["departure"].fillna(st["arrival"])
    arrival = st["arrival"].fillna(st["departure"])
    following = st["trip_id"].shift(-1) == st["trip_id"]
    segments = pd.DataFrame(
        {
            "trip_id": st["trip_id"],
            "line": st["line"],
            "u": st["station"],
            "v": st["station"].shift(-1),
            "departure": departure,
            "duration": arrival.shift(-1) - departure,
        }
    )[following.to_numpy()]
    t0, t1 = window
    segments = segments[
        (segments["departure"] >= t0)
        & (segments["departure"] < t1)
        & (segments["u"] != segments["v"])
        & (segments["duration"] >= 0)
    ]
    return segments.astype({"v": int}).reset_index(drop=True)


def drawn_edges(segments: pd.DataFrame) -> pd.DataFrame:
    """Edges between neighboring stations of each route, for drawing.

    A segment between consecutive stops of an express trip (A to D, skipping
    B and C) is left out when another trip of the route stops at A, then at
    other stations, then at D: its track is already drawn by that trip's
    segments. Loops (A, B, C, A) are kept.

    Args:
        segments: The output of ride_segments, with a route_id column.

    Returns:
        Columns route_id, u, v (undirected: u < v), one row per edge.
    """
    rows = []
    ordered = segments.sort_values(["trip_id", "departure"], kind="stable")
    for route_id, route_segments in ordered.groupby("route_id", sort=False):
        patterns = {
            (int(trip["u"].iloc[0]), *map(int, trip["v"]))
            for _, trip in route_segments.groupby("trip_id", sort=False)
        }
        adjacent, spanned = set(), set()
        for pattern in patterns:
            gaps: dict[tuple[int, int], int] = {}
            for i, a in enumerate(pattern):
                for j in range(i + 1, len(pattern)):
                    b = pattern[j]
                    if a != b:
                        key = (min(a, b), max(a, b))
                        gaps[key] = min(gaps.get(key, j - i), j - i)
            for key, gap in gaps.items():
                (adjacent if gap == 1 else spanned).add(key)
        rows += [(route_id, u, v) for u, v in sorted(adjacent - spanned)]
    return pd.DataFrame(rows, columns=["route_id", "u", "v"])


def build_graph(
    segments: pd.DataFrame,
    xy: np.ndarray,
    window: tuple[float, float],
    transfer_time: float,
    walk_radius: float,
    walk_speed: float,
    walk_detour: float,
):
    """Directed travel graph, weights in seconds.

    Nodes 0..n-1 are station hubs (where trips start and lines are changed),
    n..2n-1 arrival nodes (where trips end), then one platform node per
    (line, station). Edges: hub -> platform (half headway), platform ->
    platform (median ride), platform -> arrival (0), platform -> hub
    (transfer time), hub -> arrival (0), hub -> hub (walking).

    Args:
        segments: The output of ride_segments.
        xy: Station positions in meters, shape (n, 2).
        window: (start, end) in seconds.
        transfer_time: Cost of changing lines, in seconds.
        walk_radius: Maximum walking distance between stations, in meters.
        walk_speed: Walking speed in meters per second.
        walk_detour: Ratio of walking path length to straight distance.

    Returns:
        A CSR matrix of shape (N, N).
    """
    n = len(xy)
    window_length = window[1] - window[0]
    rides = segments.groupby(["line", "u", "v"], as_index=False)["duration"].median()
    boardings = segments.groupby(["line", "u"]).size().reset_index(name="count")
    platforms = pd.concat(
        [rides[["line", "u"]], rides[["line", "v"]].set_axis(["line", "u"], axis=1)]
    ).drop_duplicates()
    platforms["node"] = 2 * n + np.arange(len(platforms))
    node = platforms.set_index(["line", "u"])["node"]

    def platform(lines, stations):
        return node.loc[list(zip(lines, stations))].to_numpy()

    head_u = platform(rides["line"], rides["u"])
    head_v = platform(rides["line"], rides["v"])
    board = platform(boardings["line"], boardings["u"])
    all_platforms = platforms["node"].to_numpy()
    platform_station = platforms["u"].to_numpy()

    pairs = KDTree(xy).query_pairs(walk_radius, output_type="ndarray")
    walk = (
        np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        * walk_detour
        / walk_speed
        if len(pairs)
        else np.zeros(0)
    )
    edges = [
        (
            boardings["u"].to_numpy(),
            board,
            window_length / boardings["count"].to_numpy() / 2,
        ),
        (head_u, head_v, rides["duration"].to_numpy()),
        (all_platforms, platform_station + n, np.zeros(len(platforms))),
        (all_platforms, platform_station, np.full(len(platforms), transfer_time)),
        (np.arange(n), np.arange(n) + n, np.zeros(n)),
        (pairs[:, 0], pairs[:, 1], walk),
        (pairs[:, 1], pairs[:, 0], walk),
    ]
    src, dst, weight = (np.concatenate([e[k] for e in edges]) for k in range(3))
    table = (
        pd.DataFrame({"src": src.astype(int), "dst": dst.astype(int), "w": weight})
        .groupby(["src", "dst"], as_index=False)["w"]
        .min()
    )
    size = 2 * n + len(platforms)
    return coo_matrix(
        (np.maximum(table["w"], _MIN_WEIGHT), (table["src"], table["dst"])),
        shape=(size, size),
    ).tocsr()


def travel_time_matrix(graph, n: int) -> np.ndarray:
    """Station-to-station travel times in minutes (NaN if unreachable)."""
    seconds = dijkstra(graph, directed=True, indices=np.arange(n))[:, n : 2 * n]
    minutes = np.where(np.isfinite(seconds), seconds / 60, np.nan)
    np.fill_diagonal(minutes, 0.0)
    return minutes.astype(np.float32)


# --- I/O ---------------------------------------------------------------------


def download(url: str, path: Path) -> Path:
    """Download a file unless it is already there."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as response, open(path, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
    return path


def load_catalog(refresh: bool = False) -> pd.DataFrame:
    """The Mobility Database feed catalog (GTFS schedule feeds only)."""
    path = CACHE_DIR / "feeds_v2.csv"
    if refresh and path.exists():
        path.unlink()
    catalog = pd.read_csv(download(CATALOG_URL, path), dtype=str).fillna("")
    return catalog[catalog["data_type"] == "gtfs"]


def search_catalog(catalog: pd.DataFrame, text: str) -> pd.DataFrame:
    """Catalog feeds whose location, provider or name contain text as words.

    Active feeds come first, then those whose municipality or subdivision is
    exactly the text, then official feeds.
    """
    columns = [
        "location.municipality",
        "location.subdivision_name",
        "location.country_code",
        "provider",
        "name",
    ]
    haystack = catalog[columns].agg(" ".join, axis=1)
    pattern = rf"\b{re.escape(text)}\b"
    found = catalog[haystack.str.contains(pattern, case=False, regex=True)]
    place = found[["location.municipality", "location.subdivision_name"]]
    rank = pd.DataFrame(
        {
            "inactive": found["status"] != "active",
            "elsewhere": ~place.apply(lambda c: c.str.lower() == text.lower()).any(
                axis=1
            ),
            "unofficial": found["is_official"].str.lower() != "true",
        }
    )
    return found.loc[rank.sort_values(list(rank.columns), kind="stable").index]


def resolve_feed(feed: str) -> Path:
    """A local GTFS zip for a catalog id, a URL or a path."""
    if Path(feed).exists():
        return Path(feed)
    if feed.startswith(("http://", "https://")):
        digest = hashlib.sha256(feed.encode()).hexdigest()[:12]
        return download(feed, CACHE_DIR / f"url-{digest}.zip")
    catalog = load_catalog().set_index("id")
    if feed not in catalog.index:
        raise SystemExit(f"Unknown feed id {feed!r}; try --search")
    row = {str(k): str(v) for k, v in catalog.loc[feed].items()}
    if row["urls.authentication_type"] not in ("", "0"):
        raise SystemExit(
            f"Feed {feed} needs authentication: {row['urls.authentication_info']}"
        )
    if row["status"] != "active":
        print(f"Warning: feed {feed} has status {row['status']!r}")
    url = row["urls.latest"] or row["urls.direct_download"]
    return download(url, CACHE_DIR / f"{feed}.zip")


class GtfsZip:
    """Reads tables of a GTFS zip, all columns as strings."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path)
        # Some feeds nest the files in a folder.
        self.members = {Path(n).name: n for n in self.zip.namelist()}

    def has(self, table: str) -> bool:
        return f"{table}.txt" in self.members

    def read(self, table: str, **kwargs) -> pd.DataFrame:
        with self.zip.open(self.members[f"{table}.txt"]) as f:
            text = io.TextIOWrapper(f, encoding="utf-8-sig")
            return pd.read_csv(text, dtype=str, keep_default_na=False, **kwargs)

    def read_optional(self, table: str) -> pd.DataFrame | None:
        return self.read(table) if self.has(table) else None

    def read_stop_times(self, trip_ids: set[str]) -> pd.DataFrame:
        """stop_times.txt rows of the given trips, read in chunks."""
        columns = [
            "trip_id",
            "arrival_time",
            "departure_time",
            "stop_id",
            "stop_sequence",
        ]
        with self.zip.open(self.members["stop_times.txt"]) as f:
            chunks = pd.read_csv(
                io.TextIOWrapper(f, encoding="utf-8-sig"),
                dtype=str,
                keep_default_na=False,
                usecols=columns,
                chunksize=1_000_000,
            )
            return pd.concat(chunk[chunk["trip_id"].isin(trip_ids)] for chunk in chunks)


def build(args) -> None:
    gtfs = GtfsZip(resolve_feed(args.feed))
    modes = [m.strip() for m in args.modes.split(",")]
    if unknown := set(modes) - set(MODES):
        raise SystemExit(f"Unknown modes {sorted(unknown)}; choose from {list(MODES)}")
    window = parse_window(args.window)

    routes = gtfs.read("routes")
    routes["mode"] = [route_mode(int(t)) for t in routes["route_type"]]
    routes = routes[routes["mode"].isin(modes)].set_index("route_id")
    trips = gtfs.read("trips")
    trips = trips[trips["route_id"].isin(routes.index)]
    calendar = gtfs.read_optional("calendar")
    calendar_dates = gtfs.read_optional("calendar_dates")
    date = (
        datetime.datetime.strptime(args.date, "%Y%m%d").date()
        if args.date
        else choose_date(calendar, calendar_dates, trips, datetime.date.today())
    )
    trips = trips[
        trips["service_id"].isin(active_services(calendar, calendar_dates, date))
    ]
    print(
        f"{date:%A %Y-%m-%d}: {len(trips)} trips on {trips['route_id'].nunique()} routes"
    )
    if trips.empty:
        raise SystemExit("No trips: try another --date or --modes")

    stop_times = gtfs.read_stop_times(set(trips["trip_id"]))
    stations, stop_station = assign_stations(
        gtfs.read("stops"), set(stop_times["stop_id"]), args.merge_radius
    )
    direction = trips.get("direction_id", pd.Series("", index=trips.index))
    trip_line = pd.Series(
        (trips["route_id"] + "/" + direction.fillna("")).to_numpy(),
        index=trips["trip_id"],
    )
    stop_times = pd.DataFrame(
        {
            "trip_id": stop_times["trip_id"].to_numpy(),
            "line": trip_line.loc[stop_times["trip_id"]].to_numpy(),
            "stop_sequence": stop_times["stop_sequence"].astype(int).to_numpy(),
            "station": stop_station.loc[stop_times["stop_id"]].to_numpy(),
            "arrival": parse_times(stop_times["arrival_time"]).to_numpy(),
            "departure": parse_times(stop_times["departure_time"]).to_numpy(),
        }
    )
    segments = ride_segments(stop_times, window)

    # Keep the stations served within the window.
    served = np.union1d(segments["u"], segments["v"])
    renumber = pd.Series(np.arange(len(served)), index=served)
    stations = stations.loc[served].reset_index(drop=True)
    segments[["u", "v"]] = segments[["u", "v"]].apply(
        lambda c: renumber.loc[c].to_numpy()
    )

    origin = (float(stations["lon"].mean()), float(stations["lat"].mean()))
    x, y = project(stations["lon"].to_numpy(), stations["lat"].to_numpy(), origin)
    stations["x"], stations["y"] = x.round(1), y.round(1)
    graph = build_graph(
        segments,
        np.column_stack([x, y]),
        window,
        transfer_time=args.transfer_time,
        walk_radius=args.walk_radius,
        walk_speed=args.walk_speed,
        walk_detour=args.walk_detour,
    )
    minutes = travel_time_matrix(graph, len(stations))

    segments["route_id"] = segments["line"].str.rsplit("/", n=1).str[0]
    no_name = pd.Series("", index=routes.index)
    short_names = routes.get("route_short_name", no_name)
    route_names = short_names.where(
        short_names != "", routes.get("route_long_name", no_name)
    )
    per_station = segments.melt(id_vars="route_id", value_vars=["u", "v"])
    per_station["name"] = route_names.loc[per_station["route_id"]].to_numpy()
    per_station["mode"] = routes["mode"].loc[per_station["route_id"]].to_numpy()
    by_station = per_station.groupby("value")
    stations["modes"] = by_station["mode"].agg(lambda m: "|".join(sorted(set(m))))
    stations["lines"] = by_station["name"].agg(lambda m: "|".join(sorted(set(m))))

    route_info = {str(k): v for k, v in routes.to_dict("index").items()}
    network_routes = []
    for route_id, group in drawn_edges(segments).groupby("route_id"):
        pairs = group[["u", "v"]].to_numpy()
        info = route_info[str(route_id)]
        color = info.get("route_color", "")
        network_routes.append(
            {
                "route_id": route_id,
                "name": route_names.loc[route_id],
                "mode": info["mode"],
                "color": f"#{color}" if color else None,
                "edges": pairs.tolist(),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.name
    stations.to_csv(f"{stem}_stations.csv", index=False)
    np.save(f"{stem}_travel_times.npy", minutes)
    parameters = {
        k: getattr(args, k)
        for k in [
            "modes",
            "transfer_time",
            "merge_radius",
            "walk_radius",
            "walk_speed",
            "walk_detour",
        ]
    }
    with open(f"{stem}_network.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feed": args.feed,
                "date": date.isoformat(),
                "window": args.window,
                "parameters": parameters,
                "projection_origin": list(origin),
                "routes": network_routes,
            },
            f,
            ensure_ascii=False,
        )
    unreachable = np.isnan(minutes).mean()
    print(
        f"Wrote {len(stations)} stations, {len(network_routes)} routes to {stem}_*"
        f" (median travel time {np.nanmedian(minutes):.0f} min,"
        f" {unreachable:.1%} pairs unreachable)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build station-to-station transit travel times from a GTFS feed."
    )
    parser.add_argument(
        "--search", help="List catalog feeds matching this text and exit."
    )
    parser.add_argument(
        "--feed",
        default=DEFAULT_FEED,
        help="Mobility Database feed id, GTFS zip URL or local path.",
    )
    parser.add_argument(
        "--modes", default="metro,rail", help=f"Comma-separated, among {list(MODES)}."
    )
    parser.add_argument(
        "--date", help="Service day YYYYMMDD (default: a typical Tuesday of the feed)."
    )
    parser.add_argument("--window", default="08:00-09:00")
    parser.add_argument(
        "--transfer-time", type=float, default=180.0, help="Seconds per change of line."
    )
    parser.add_argument("--merge-radius", type=float, default=300.0, help="Meters.")
    parser.add_argument("--walk-radius", type=float, default=500.0, help="Meters.")
    parser.add_argument("--walk-speed", type=float, default=1.2, help="Meters/second.")
    parser.add_argument("--walk-detour", type=float, default=1.3)
    parser.add_argument("--name", default="paris", help="Output file name prefix.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--refresh-catalog", action="store_true", help="Download the catalog again."
    )
    args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):  # feed names are not all ASCII
        sys.stdout.reconfigure(encoding="utf-8")

    if args.search:
        found = search_catalog(load_catalog(args.refresh_catalog), args.search)
        columns = [
            "id",
            "status",
            "location.country_code",
            "location.municipality",
            "provider",
            "name",
        ]
        with pd.option_context("display.max_rows", 100, "display.width", 200):
            print(found[columns].to_string(index=False) if len(found) else "No match")
        return
    build(args)


if __name__ == "__main__":
    main()
