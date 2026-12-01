"""Shared DuckDB connection and SHA-256 verification for `<root>/diagnostics/`.

Both `facts.py` and `workbench.py` read the published `diagnostics/` parquet tables
(`ads.parquet`, `history.parquet`, and for workbench `buildings.parquet`) against
`meta.json`. Sharing one `DiagnosticsStore` per `(folder, file signatures)` keeps a
single 256 MB single-threaded DuckDB connection and verifies each parquet file's
SHA-256 once instead of twice, while cleanly closing replaced connections on republish.
"""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from pathlib import Path

import duckdb

FOLDER = "diagnostics"
META = "meta.json"
TABLES = ("ads", "buildings", "history")
REFUSED_MESSAGE = (
    "The published diagnostics do not match their record, so they are not "
    "shown until the next publish."
)


class Refused(Exception):
    """A parquet table in `diagnostics/` does not match `meta.json`."""


def sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_sha(meta: dict, stem: str, filename: str | None = None) -> str | None:
    """Return the expected SHA-256 recorded in `meta` for `<stem>.parquet`."""
    filename = filename or f"{stem}.parquet"
    shas = meta.get("sha256")
    if isinstance(shas, dict):
        found = shas.get(filename) or shas.get(stem)
        if isinstance(found, str) and found:
            return found
    direct = meta.get(f"{stem}_sha256")
    if isinstance(direct, str) and direct:
        return direct
    files = meta.get("files")
    if isinstance(files, dict):
        found = files.get(filename) or files.get(stem)
        if isinstance(found, str) and found:
            return found
    return None


def _close_connection(conn: duckdb.DuckDBPyConnection, lock: threading.Lock) -> None:
    """Close a DuckDB connection safely under its query lock."""
    with lock:
        conn.close()


class ConnectionHandle:
    """Ref-counted DuckDB connection owner with a cycle-free finalizer."""

    def __init__(self, connection: duckdb.DuckDBPyConnection, lock: threading.Lock):
        self.connection = connection
        self.lock = lock
        self.closed = False
        self._finalizer = weakref.finalize(self, _close_connection, connection, lock)

    def close(self) -> None:
        self.closed = True
        self._finalizer()


class DiagnosticsStore:
    """One shared single-threaded DuckDB connection over verified `diagnostics/` tables."""

    def __init__(
        self,
        folder: Path,
        folder_key: str,
        meta: dict,
        meta_stamp: tuple[int, int],
    ):
        self.folder = folder
        self.folder_key = folder_key
        self.meta = meta
        self.meta_stamp = meta_stamp
        self.lock = threading.Lock()
        connection = duckdb.connect()
        self._handle = ConnectionHandle(connection, self.lock)
        try:
            connection.execute("SET threads = 1")
            connection.execute("SET memory_limit = '256MB'")
        except Exception:
            self._handle.close()
            raise
        self.connection = connection
        self.file_stamps: dict[str, tuple[int, int]] = {}
        self.ad_types: dict[str, str] = {}
        self.building_types: dict[str, str] = {}
        self.history_types: dict[str, str] = {}

    @property
    def closed(self) -> bool:
        return self._handle.closed

    @property
    def handle(self) -> ConnectionHandle:
        return self._handle

    def close(self) -> None:
        """Close the DuckDB connection safely under the query lock."""
        self._handle.close()

    def stamp_for(self, tables: tuple[str, ...]) -> tuple:
        """Return the canonical cache stamp for `tables` on this store."""
        with self.lock:
            return (
                self.folder_key,
                self.meta_stamp,
                tuple((stem, self.file_stamps[stem]) for stem in tables),
            )

    def attach(
        self,
        tables: tuple[str, ...],
        file_stamps: dict[str, tuple[int, int]],
    ) -> None:
        """Create or refresh views for `tables` on the shared DuckDB connection."""
        with self.lock:
            for stem in tables:
                if stem not in TABLES:
                    raise ValueError(f"Unsupported diagnostics table: {stem!r}")
                quoted = str((self.folder / f"{stem}.parquet").resolve()).replace(
                    "'", "''"
                )
                self.connection.execute(
                    f"CREATE OR REPLACE VIEW {stem}_raw AS "
                    f"SELECT * FROM read_parquet('{quoted}')"
                )
                if stem == "ads":
                    self._attach_ads()
                elif stem == "buildings":
                    self._attach_buildings()
                else:
                    self.connection.execute(
                        "CREATE OR REPLACE VIEW history AS SELECT * FROM history_raw"
                    )
                    self.history_types = {
                        r[0]: str(r[1])
                        for r in self.connection.execute("DESCRIBE history").fetchall()
                    }
                self.file_stamps[stem] = file_stamps[stem]

    def _attach_ads(self) -> None:
        # Normalize `flags` on `ads` if a fixture wrote strings instead of VARCHAR[].
        ad_desc = self.connection.execute("DESCRIBE ads_raw").fetchall()
        raw_ad_types = {row[0]: str(row[1]) for row in ad_desc}
        flag_type = raw_ad_types.get("flags", "").upper()
        if "[]" in flag_type or "LIST" in flag_type:
            self.connection.execute(
                "CREATE OR REPLACE VIEW ads AS SELECT * FROM ads_raw"
            )
        elif "VARCHAR" in flag_type:
            self.connection.execute(
                "CREATE OR REPLACE VIEW ads AS SELECT * REPLACE ("
                "CASE WHEN flags IS NULL OR trim(flags) = '' THEN []::VARCHAR[] "
                "WHEN starts_with(trim(flags), '[') "
                "THEN from_json(flags, '[\"VARCHAR\"]') "
                "ELSE list_filter(string_split(flags, ','), x -> x <> '') END AS flags"
                ") FROM ads_raw"
            )
        else:
            self.connection.execute(
                "CREATE OR REPLACE VIEW ads AS SELECT *, []::VARCHAR[] AS flags FROM ads_raw"
            )
        self.ad_types = {
            r[0]: str(r[1]) for r in self.connection.execute("DESCRIBE ads").fetchall()
        }

    def _attach_buildings(self) -> None:
        bld_desc = self.connection.execute("DESCRIBE buildings_raw").fetchall()
        raw_bld_types = {row[0]: str(row[1]) for row in bld_desc}
        extra_bld = []
        if "zone" not in raw_bld_types:
            extra_bld.append("NULL::VARCHAR AS zone")
        if "level" not in raw_bld_types:
            extra_bld.append("NULL::DOUBLE AS level")
        if "level_sd" not in raw_bld_types:
            extra_bld.append("NULL::DOUBLE AS level_sd")
        bld_select = (
            "SELECT *, " + ", ".join(extra_bld) + " FROM buildings_raw"
            if extra_bld
            else "SELECT * FROM buildings_raw"
        )
        self.connection.execute(f"CREATE OR REPLACE VIEW buildings AS {bld_select}")
        self.building_types = {
            r[0]: str(r[1])
            for r in self.connection.execute("DESCRIBE buildings").fetchall()
        }


_store_lock = threading.Lock()
_current_store: DiagnosticsStore | None = None
_refused: set[tuple[str, tuple[int, int], str, tuple[int, int]]] = set()


def _record_refused(
    folder_key: str,
    meta_stamp: tuple[int, int],
    stem: str,
    file_stamp: tuple[int, int],
) -> None:
    global _refused
    _refused = {
        entry for entry in _refused if entry[0] == folder_key and entry[1] == meta_stamp
    }
    _refused.add((folder_key, meta_stamp, stem, file_stamp))


def open_store(root: Path, tables: tuple[str, ...]) -> DiagnosticsStore | None:
    """Return the shared `DiagnosticsStore` with `tables` verified and attached.

    Returns `None` when `diagnostics/meta.json` or any requested parquet file is absent
    or unreadable. Raises `Refused` when any requested parquet file fails SHA-256
    verification against `meta.json`.
    """
    global _current_store

    folder = Path(root) / FOLDER
    meta_path = folder / META
    paths = {stem: folder / f"{stem}.parquet" for stem in tables}
    try:
        meta_stat = meta_path.stat()
        stats = {stem: path.stat() for stem, path in paths.items()}
    except OSError:
        return None

    folder_key = str(folder.resolve())
    meta_stamp = (meta_stat.st_mtime_ns, meta_stat.st_size)
    file_stamps = {
        stem: (stats[stem].st_mtime_ns, stats[stem].st_size) for stem in tables
    }

    with _store_lock:
        for stem in tables:
            if (folder_key, meta_stamp, stem, file_stamps[stem]) in _refused:
                raise Refused(REFUSED_MESSAGE)

        store = _current_store
        if (
            store is not None
            and not store.closed
            and store.folder_key == folder_key
            and store.meta_stamp == meta_stamp
        ):
            missing = tuple(
                stem
                for stem in tables
                if store.file_stamps.get(stem) != file_stamps[stem]
            )
            if not missing:
                return store
            for stem in missing:
                expected = expected_sha(store.meta, stem)
                if not expected or expected != sha256(paths[stem]):
                    _record_refused(folder_key, meta_stamp, stem, file_stamps[stem])
                    raise Refused(REFUSED_MESSAGE)
            store.attach(missing, {stem: file_stamps[stem] for stem in missing})
            return store

        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None

        for stem in tables:
            expected = expected_sha(meta, stem)
            if not expected or expected != sha256(paths[stem]):
                _record_refused(folder_key, meta_stamp, stem, file_stamps[stem])
                raise Refused(REFUSED_MESSAGE)

        new_store = DiagnosticsStore(folder, folder_key, meta, meta_stamp)
        try:
            new_store.attach(tables, file_stamps)
        except Exception:
            new_store.close()
            raise
        _current_store = new_store
        return new_store
