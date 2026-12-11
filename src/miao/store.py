"""TensorStore handle creation and management."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import tensorstore as ts

if TYPE_CHECKING:  # zarr_meta imports this module, so the name is imported for annotations only
    from miao.zarr_meta import StoreFormat

_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")

# The process that has read through tensorstore. Its first read starts threads, and from then on
# tensorstore aborts any process forked from it ("fork() use detected") at the child's own first
# read. A forked child inherits this value; a spawned or forkserver child imports miao afresh.
_io_pid: int | None = None


class ForkedProcessError(RuntimeError):
    """miao was asked to read in a process forked from one that had already read through
    tensorstore, which tensorstore would abort."""


def check_not_forked() -> None:
    """Refuse, with an error that says what to change, a read that tensorstore would abort, and
    otherwise note that this process reads through tensorstore. Call it before tensorstore I/O."""
    global _io_pid
    pid = os.getpid()
    if _io_pid is not None and _io_pid != pid:
        raise ForkedProcessError(
            f"miao cannot read in this process (pid {pid}): it was forked from a process (pid "
            f"{_io_pid}) that had already read data through tensorstore, and tensorstore aborts "
            "such a process at its first read (\"fork() use detected\").\n\n"
            "This is most likely a torch DataLoader with num_workers > 0, whose workers start "
            "by fork on Linux unless told otherwise. Start them with forkserver instead:\n\n"
            "    loader = DataLoader(dataset, num_workers=8, multiprocessing_context=\"forkserver\",\n"
            "                        persistent_workers=True)  # keep workers and their caches\n\n"
            "or with \"spawn\" where forkserver is unavailable (Windows). Either way a worker "
            "imports the main module again, so run a script's top-level code "
            "under `if __name__ == \"__main__\":`, and in a notebook define any function the "
            "workers need (an augment_fn, a collate_fn) in a .py module. Or keep num_workers=0, "
            "which reads in the main process.")
    _io_pid = pid


def is_url(path: str | Path) -> bool:
    """True when `path` is a URL that tensorstore opens as a key-value store, such as
    `gs://bucket/dir`, `s3://bucket/dir`, `https://host/dir` or `file:///dir`, and False when it is
    a local path."""
    return isinstance(path, str) and _URL.match(path) is not None


def join_path(path: str | Path, *parts: str) -> str | Path:
    """`path` / part / ...: a `Path` for a local path, a string for a URL (empty parts skipped)."""
    if is_url(path):
        parts = tuple(p.strip("/") for p in parts)
        return "/".join([path.rstrip("/"), *(p for p in parts if p)])
    return Path(path).joinpath(*parts)


def _kvstore(directory: str | Path) -> dict | str:
    """The tensorstore key-value store of a directory: the file driver, or the URL itself."""
    if is_url(directory):
        return directory.rstrip("/") + "/"
    return {"driver": "file", "path": str(directory)}


def read_json(path: str | Path) -> dict | None:
    """The JSON file at a local path or a URL; None when there is no such file."""
    if is_url(path):
        check_not_forked()
        directory, _, name = path.rpartition("/")
        found = ts.KvStore.open(directory + "/").result().read(name).result()
        return json.loads(found.value) if found.state == "value" else None
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


# What miao sets in every context unless `MiaoConfig.tensorstore_context` does: each worker's
# cache (1 GB) and how many files it reads at once.
DEFAULT_CONTEXT = {
    "cache_pool": {"total_bytes_limit": 1 << 30},
    "file_io_concurrency": {"limit": 64},
}


def create_context(settings: dict | None = None) -> ts.Context:
    """Create a shared tensorstore Context from `settings`, written in tensorstore's own names
    (`MiaoConfig.tensorstore_context`). A setting replaces miao's default of the same name."""
    return ts.Context({**DEFAULT_CONTEXT, **(settings or {})})


def open_store(
    path: str | Path,
    store_format: StoreFormat,
    context: ts.Context | None = None,
    fixed_index: dict[int, int] | None = None,
) -> ts.TensorStore:
    """Open a tensorstore handle for one pyramid level.

    Args:
        path: The level's array directory (zarr, N5), or for Neuroglancer precomputed the volume
            directory joined with the level's key. A local path, or a URL (see `is_url`).
        store_format: "zarr2", "zarr3", "n5" or "precomputed".
        context: Optional tensorstore context with cache settings.
        fixed_index: Optional {dimension: index} to pin; those dimensions are removed from the
            returned handle (see `zarr_meta.fix_axes`).
    """
    if not is_url(path):
        path = Path(path)
    if store_format == "precomputed":
        # One `info` file describes every level of a precomputed volume; a level is its key.
        if is_url(path):
            volume, _, key = path.rstrip("/").rpartition("/")
        else:
            volume, key = path.parent, path.name
        spec = {
            "driver": "neuroglancer_precomputed",
            "kvstore": _kvstore(volume),
            "scale_metadata": {"key": key},
        }
    else:
        spec = {
            "driver": {"zarr2": "zarr", "zarr3": "zarr3", "n5": "n5"}[store_format],
            "kvstore": _kvstore(path),
        }

    kwargs: dict = {"open": True}
    if context is not None:
        kwargs["context"] = context

    check_not_forked()
    store = ts.open(spec, **kwargs).result()
    if store_format == "precomputed":
        # Its domain starts at the level's voxel_offset, and it always has a channel dimension;
        # miao indexes from 0 and describes a single-channel volume as x, y, z (miao.formats).
        store = store[ts.d[:].translate_to[0]]
        if store.shape[-1] == 1:
            store = store[ts.d["channel"][0]]
    if fixed_index:
        dims = sorted(fixed_index)
        store = store[ts.d[tuple(dims)][tuple(fixed_index[d] for d in dims)]]
    return store
