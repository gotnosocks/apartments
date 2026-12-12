"""Share the text parsed from a listing's raw record across runs, keyed by its SHA-256.

The readers in `listing_codes`, `b0bedtext` and `b0textflags` parse the `raw_listing_json` of
the pipeline's 4.5 GiB records file, which takes 4 to 18 minutes single-threaded. Most records
change little between builds, so each reader keeps what it parsed for a record under
CACHE/<module>-<code hash>.parquet:

- the cache holds one row per `record_sha256`, with the parser's result as JSON in `value`;
- a run reads only `(listing_id, record_sha256)` and the record times first, finds each
  listing's latest record, and looks the cached results up by hash;
- it reads `raw_listing_json` and parses only the records no cache row holds, in worker
  processes when more than PARALLEL_ABOVE of them are missing;
- it appends the new results to the cache atomically, writing a `.tmp` file and renaming it.

The code hash in the file name takes a reader's source and the modules it reads from, so an
edit to a reader starts a fresh cache rather than mixing two parsers' results. The folder is
`/data1/apartments/frontier/cache` unless `FRONTIER_TEXT_CACHE_DIR` names another; the values
`off`, `none`, `disable` and an empty string turn the cache off.

A records file without `record_sha256` (as the older builders wrote) gets the reader's uncached
path, and so does a record with no hash or, for `listing_codes`, a record that is not JSON. The
readers then produce exactly what they produced before the cache existed.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEFAULT_DIR = Path("/data1/apartments/frontier/cache")
ENV = "FRONTIER_TEXT_CACHE_DIR"
# Parse in worker processes above this many missing records.
PARALLEL_ABOVE = 5_000
# The most workers parsing starts, whatever the machine has.
MAX_WORKERS = 8
# The rows a worker takes from the executor at a time.
CHUNK = 64
# The rows read from the records file at a time.
BATCH = 65_536
CAPTURE_TIMES = ("collected_at", "last_collected_at")


def directory() -> Path | None:
    """The cache folder, or None when the cache is off."""
    value = os.environ.get(ENV)
    if value is None:
        return DEFAULT_DIR
    value = value.strip()
    if value.lower() in ("", "0", "off", "none", "disable", "disabled"):
        return None
    return Path(value)


def code_digest(*paths: Path) -> str:
    """The SHA-256 of the given source files, in order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


class Cache:
    """One reader's parsed records, keyed by `record_sha256`."""

    def __init__(self, module: str, code: str):
        folder = directory()
        self.path = None if folder is None else folder / f"{module}-{code[:12]}.parquet"

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def load(self) -> dict[str, object]:
        """Each cached record's parsed value. A damaged or missing file reads as empty."""
        if self.path is None:
            return {}
        try:
            table = pq.read_table(self.path, columns=["record_sha256", "value"])
        except (OSError, pa.ArrowException):
            return {}
        values = {}
        for key, value in zip(
            table["record_sha256"].to_pylist(), table["value"].to_pylist()
        ):
            try:
                values[key] = json.loads(value)
            except ValueError:
                continue
        return values

    def update(self, parsed: dict[str, object]) -> None:
        """Add `parsed` to the cache, replacing a row a later parser gave the same record."""
        if self.path is None or not parsed:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix(".lock")
        with open(lock, "a") as handle:
            # Another invocation may add records between our read and our write, so the
            # update merges under the lock and replaces the file atomically.
            fcntl.flock(handle, fcntl.LOCK_EX)
            values = self.load()
            values.update(parsed)
            self._write(values)

    def _write(self, values: dict[str, object]) -> None:
        keys = sorted(values)
        table = pa.table(
            {
                "record_sha256": pa.array(keys, pa.string()),
                "value": pa.array(
                    [json.dumps(values[k], separators=(",", ":")) for k in keys],
                    pa.string(),
                ),
            }
        )
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)


def _capture_times(table, columns):
    """Latest non-null time per payload for numeric and timestamp exports."""
    if not columns:
        raise ValueError("records lack capture times")
    for times in zip(*(table[c].to_pylist() for c in columns), strict=True):
        yield max((t for t in times if t is not None), default=None)


def raw_captures(path: Path):
    """Raw code-reader fallback in export order, using each payload's last fetch.

    Older exports have only collected_at. Rows without a date cannot win,
    just as in candidates. Keep the raw text until the caller can decide
    whether this version needs parsing.
    """
    file = pq.ParquetFile(path)
    times = [c for c in CAPTURE_TIMES if c in file.schema_arrow.names]
    for batch in file.iter_batches(
        batch_size=BATCH, columns=["listing_id", *times, "raw_listing_json"]
    ):
        for lid, at, raw in zip(
            batch.column("listing_id").to_pylist(),
            _capture_times(batch, times),
            batch.column("raw_listing_json").to_pylist(),
            strict=True,
        ):
            if at is not None:
                yield str(lid), at, raw


def candidates(
    path: Path, ids: set[str] | None = None, times=("collected_at",)
) -> list[tuple[str, object, str]] | None:
    """The rows that are a listing's latest so far by the latest of `times`, in file order, as
    `(listing_id, time, record_sha256)`. None when the file has no record hashes to key on.

    A row with no time is no listing's latest, and a row no later than the listing's latest so
    far cannot replace it, as in the readers' uncached walks over the row groups."""
    file = pq.ParquetFile(path)
    names = set(file.schema_arrow.names)
    if "record_sha256" not in names:
        return None
    columns = [c for c in times if c in names]
    best: dict[str, object] = {}
    out = []
    for group in range(file.num_row_groups):
        head = file.read_row_group(
            group, columns=["listing_id", "record_sha256", *columns]
        )
        lids = [str(x) for x in head["listing_id"].to_pylist()]
        ats = _capture_times(head, columns)
        hashes = head["record_sha256"].to_pylist()
        for lid, at, sha in zip(lids, ats, hashes):
            if at is None or (ids is not None and lid not in ids):
                continue
            if sha is None:
                return None
            if lid not in best or best[lid] < at:
                best[lid] = at
                out.append((lid, at, sha))
    return out


def batches(path: Path, hashes: set[str]):
    """The `(record_sha256, raw_listing_json)` pairs of the records whose hash is in `hashes`,
    a batch of rows at a time, so the raw texts of a whole records file never sit in memory."""
    if not hashes:
        return
    wanted = pa.array(sorted(hashes), pa.string())
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(
        columns=["record_sha256", "raw_listing_json"], batch_size=BATCH
    ):
        mask = pc.is_in(batch.column("record_sha256"), value_set=wanted)
        if not pc.any(mask).as_py():
            continue
        keys = batch.column("record_sha256").filter(mask).to_pylist()
        raws = batch.column("raw_listing_json").filter(mask).to_pylist()
        yield keys, raws


def parsed(
    path: Path, rows: list[tuple[str, object, str]], cache: Cache, parse
) -> dict[str, object]:
    """Each row's record hash and the parser's result, from the cache or from the record.

    `parse(raw)` takes a record's text and returns what the reader keeps for it, JSON-written
    to the cache as it is. The records file is read a batch at a time, and the uncached records
    go to worker processes when there are more than PARALLEL_ABOVE of them."""
    hashes = list(dict.fromkeys(sha for _, _, sha in rows))
    values = cache.load()
    missing = {sha for sha in hashes if sha not in values}
    if not missing:
        return values
    pool = None
    if len(missing) > PARALLEL_ABOVE:
        pool = ProcessPoolExecutor(min(MAX_WORKERS, os.cpu_count() or 1))
    added = {}
    try:
        for keys, raws in batches(path, missing):
            if pool is None:
                results = [parse(raw) for raw in raws]
            else:
                results = list(pool.map(parse, raws, chunksize=CHUNK))
            added.update(zip(keys, results))
            missing.difference_update(keys)
    finally:
        if pool is not None:
            pool.shutdown()
    # A hash the records file no longer holds reads as a record with no text.
    for sha in missing:
        added[sha] = parse(None)
    cache.update(added)
    values.update(added)
    return values
