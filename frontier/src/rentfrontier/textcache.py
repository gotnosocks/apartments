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
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import pyarrow as pa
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
# A single raw record can expand into tens of kilobytes of Unicode.
# Keep the large text columns and worker queues much smaller than the index.
# Disable Parquet pre-buffering too: recent Arrow versions can retain all the
# compressed column chunks even when iter_batches returns small batches.
RAW_BATCH = 4096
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

    def load(self, *, encoded=False, wanted=None) -> dict[str, object]:
        """Read valid hits in batches. Large readers can defer expanding nested lists."""
        values = {}
        if self.path is None:
            return values
        try:
            file = pq.ParquetFile(self.path, pre_buffer=False)
            if not {"record_sha256", "value"} <= set(file.schema_arrow.names):
                return {}
            for batch in file.iter_batches(
                batch_size=BATCH, columns=["record_sha256", "value"]
            ):
                for key, value in zip(
                    batch[0].to_pylist(), batch[1].to_pylist(), strict=True
                ):
                    if not isinstance(value, str) or not isinstance(key, str):
                        continue
                    if wanted is not None and key not in wanted:
                        continue
                    try:
                        decoded = json.loads(value)
                    except ValueError:
                        continue
                    values[key] = value if encoded else decoded
        except (OSError, pa.ArrowException):
            return {}
        return values

    def update(self, parsed: dict[str, object], *, encoded=False) -> None:
        """Merge under the lock in case another run added records since load()."""
        if self.path is None or not parsed:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix(".lock")
        with open(lock, "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            values = self.load(encoded=True)
            if encoded:
                values.update(parsed)
            else:
                values.update((k, encode(v)) for k, v in parsed.items())
            self._write(values)

    def _write(self, values) -> None:
        schema = pa.schema([("record_sha256", pa.string()), ("value", pa.string())])
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            keys = iter(sorted(values))
            with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
                while batch := list(islice(keys, BATCH)):
                    writer.write_table(
                        pa.table([batch, [values[k] for k in batch]], schema=schema)
                    )
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, separators=(",", ":"))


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
    file = pq.ParquetFile(path, pre_buffer=False)
    times = [c for c in CAPTURE_TIMES if c in file.schema_arrow.names]
    for batch in file.iter_batches(
        batch_size=RAW_BATCH,
        columns=["listing_id", *times, "raw_listing_json"],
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
    file = pq.ParquetFile(path, pre_buffer=False)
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
    file = pq.ParquetFile(path, pre_buffer=False)
    for batch in file.iter_batches(
        columns=["record_sha256", "raw_listing_json"],
        batch_size=RAW_BATCH,
    ):
        # Reuse the Python set. Arrow is_in would rebuild a multi-million-key
        # index for each batch on a cold run.
        indices = [i for i, key in enumerate(batch[0].to_pylist()) if key in hashes]
        if indices:
            yield batch[0].take(indices).to_pylist(), batch[1].take(indices).to_pylist()
        if not hashes:
            break


def parsed(
    path: Path,
    rows: list[tuple[str, object, str]],
    cache: Cache,
    parse,
    *,
    encoded=False,
) -> dict[str, object]:
    """Each row's record hash and the parser's result, from the cache or from the record.

    `parse(raw)` takes a record's text and returns what the reader keeps for it, JSON-written
    to the cache as it is. The records file is read a batch at a time, and the uncached records
    go to worker processes when there are more than PARALLEL_ABOVE of them.
    With encoded=True return each value as a JSON string (even on a cold run)."""
    missing = {sha for _, _, sha in rows}
    values = cache.load(encoded=encoded, wanted=missing)
    missing.difference_update(values)
    if not missing:
        return values
    pool = None
    if len(missing) > PARALLEL_ABOVE:
        # Workers also retain raw text and parsed results until a batch returns.
        workers = min(MAX_WORKERS, os.cpu_count() or 1)
        # Avoid forking a multithreaded Arrow reader with a large hash index.
        pool = ProcessPoolExecutor(
            min(workers, 3) if encoded else workers,
            mp_context=multiprocessing.get_context("spawn") if encoded else None,
        )
    added = {}
    try:
        for keys, raws in batches(path, missing):
            if pool is None:
                results = [parse(raw) for raw in raws]
            else:
                results = list(pool.map(parse, raws, chunksize=CHUNK))
            added.update(
                zip(keys, map(encode, results) if encoded else results, strict=True)
            )
            missing.difference_update(keys)
    finally:
        if pool is not None:
            pool.shutdown()
    # A hash the records file no longer holds reads as a record with no text.
    for sha in missing:
        added[sha] = encode(parse(None)) if encoded else parse(None)
    cache.update(added, encoded=encoded)
    if not values:
        return added
    values.update(added)
    return values
