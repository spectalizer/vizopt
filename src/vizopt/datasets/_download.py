"""Cached downloads of the source files of `vizopt.datasets`."""

import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

_TIMEOUT_S = 60
# Some servers reject the default user agent of urllib.
_USER_AGENT = "vizopt"


def user_cache_dir() -> Path:
    """Default download directory: `vizopt` in the user's cache directory."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(base) / "vizopt" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "vizopt"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vizopt"


def download(url: str, cache_dir: str | Path | None = None) -> Path:
    """Download a file unless it is already in the cache.

    The file only appears in the cache once it is complete, so an interrupted
    download is not mistaken for a cached one.

    Args:
        url: Address of the file; its last path segment is the cached name.
        cache_dir: Directory of the cached files, created if missing. None for
            the per-user cache directory.

    Returns:
        Path of the cached file.
    """
    directory = user_cache_dir() if cache_dir is None else Path(cache_dir)
    path = directory / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} to {directory}")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / path.name
        with (
            urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response,
            open(partial, "wb") as f,
        ):
            shutil.copyfileobj(response, f)
            expected = response.headers.get("Content-Length")
        if expected is not None and partial.stat().st_size != int(expected):
            raise OSError(f"Incomplete download of {url}")
        partial.replace(path)
    return path
