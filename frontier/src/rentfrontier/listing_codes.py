"""Every coded amenity and feature on each listing's latest raw StreetEasy record.

`building_gym` reads only the GYM code from a listing's amenity list. Here I read every code
list of the record, so a model can try them all:

1. `propertyDetails.amenities`: `list` (building amenities such as POOL or CONCIERGE),
   `parkingTypes`, `sharedOutdoorSpaceTypes` and `storageSpaceTypes`;
2. `propertyDetails.features`: `list` (unit features such as CENTRAL_AC), `fireplaceTypes`,
   `privateOutdoorSpaceTypes` and `views`;
3. `propertyDetails.roomCount`, the counts of photos, floor plans and videos under `media`,
   whether `media.tour3dUrl` is set, and `listingSource.sourceType`.

I use the last capture of each distinct record, including a recapture after an intervening
edit. Older files have only `collected_at`. To hold 2.2 million listings in a few
hundred megabytes, I store each code list as a bit mask over the codes seen so far in that
list, and write the masks out as one 0/1 column per code, named `<list>:<code>`. A listing
with an empty amenity list gets `states_amenities` 0, and one with an empty feature list gets
`states_features` 0, since brokers often leave the lists out.

    python -m rentfrontier.listing_codes OUT_DIR [RECORDS]

writes OUT_DIR/listing-codes.parquet and OUT_DIR/provenance.json.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import textcache
from .unit_features import RECORDS

LISTS = {
    "amen": ("amenities", "list"),
    "parking": ("amenities", "parkingTypes"),
    "shared_outdoor": ("amenities", "sharedOutdoorSpaceTypes"),
    "storage": ("amenities", "storageSpaceTypes"),
    "feat": ("features", "list"),
    "fireplace": ("features", "fireplaceTypes"),
    "private_outdoor": ("features", "privateOutdoorSpaceTypes"),
    "views": ("features", "views"),
}
COUNTS = ("rooms", "photos", "floorplans", "videos", "tour3d")


class Codes:
    """The codes seen in one list, each with its bit."""

    def __init__(self):
        self.bit: dict[str, int] = {}

    def mask(self, codes) -> int:
        m = 0
        for c in codes or ():
            if not isinstance(c, str):
                continue
            if c not in self.bit:
                self.bit[c] = len(self.bit)
            m |= 1 << self.bit[c]
        return m


def parse_codes(raw: str) -> tuple | None:
    """The code lists, counts and source type of one raw record, or None when it isn't JSON.

    The code lists are kept in each list's order, without a bit, so a cache can hold them for a
    later run whose codes, and so bits, differ."""
    try:
        j = json.loads(raw)
    except (TypeError, ValueError):
        return None
    pd_ = j.get("propertyDetails") or {}
    lists = tuple(
        tuple(c for c in ((pd_.get(a) or {}).get(b)) or () if isinstance(c, str))
        for a, b in LISTS.values()
    )
    media = j.get("media") or {}
    counts = (
        pd_.get("roomCount"),
        len(media.get("photos") or ()),
        len(media.get("floorPlans") or ()),
        len(media.get("videos") or ()),
        int(bool(media.get("tour3dUrl"))),
    )
    source = (j.get("listingSource") or {}).get("sourceType")
    return lists, counts, source


def parse(raw: str, codes: dict[str, Codes]) -> tuple | None:
    """The masks, counts and source type of one raw record, or None when it isn't JSON."""
    parsed = parse_codes(raw)
    if parsed is None:
        return None
    lists, counts, source = parsed
    masks = tuple(codes[k].mask(codes_seen) for k, codes_seen in zip(LISTS, lists))
    return masks, counts, source


def scan(records: Path = RECORDS) -> tuple[pd.DataFrame, dict[str, Codes]]:
    """Each listing's latest record, parsed: masks and counts by listing_id."""
    cache = textcache.Cache("listing-codes", textcache.code_digest(Path(__file__)))
    if not cache.enabled:
        return _scan_uncached(records)
    rows = textcache.candidates(records, times=textcache.CAPTURE_TIMES)
    if rows is None:
        return _scan_uncached(records)
    # Keep nested code lists serialized until their masks are assigned. Keep
    # every running winner, since an earlier version can introduce a code.
    values = textcache.parsed(records, rows, cache, parse_codes, encoded=True)
    # A record that is not JSON keeps the latest JSON record before it, so the reader's walk
    # can reach past a candidate; it reads every row when that happens (it is rare).
    codes = {k: Codes() for k in LISTS}
    latest: dict[str, tuple] = {}
    for lid, at, sha in rows:
        parsed = json.loads(values[sha])
        if parsed is None:
            del rows, values, latest
            return _scan_uncached(records)
        lists, counts, source = parsed
        masks = tuple(codes[k].mask(codes_seen) for k, codes_seen in zip(LISTS, lists))
        latest[lid] = (at, masks, counts, source)
    del rows, values
    return _frame(latest), codes


def _frame(latest: dict[str, tuple]) -> pd.DataFrame:
    # Build one inferred column at a time. Holding all the Python lists and
    # asking pandas to consolidate them doubles the peak on a full refresh.
    out = {
        "listing_id": pd.Series(list(latest)),
        "collected_at": pd.Series([v[0] for v in latest.values()]),
    }
    for n, k in enumerate(LISTS):
        out[f"mask_{k}"] = pd.Series([v[1][n] for v in latest.values()])
    for n, k in enumerate(COUNTS):
        out[k] = pd.Series([v[2][n] for v in latest.values()])
    out["source_type"] = pd.Series([v[3] for v in latest.values()])
    return pd.DataFrame(out, copy=False)


def _scan_uncached(records: Path = RECORDS) -> tuple[pd.DataFrame, dict[str, Codes]]:
    """`scan` without the record cache, reading the records file's JSON row by row."""
    codes = {k: Codes() for k in LISTS}
    latest: dict[str, tuple] = {}
    for lid, at, raw in textcache.raw_captures(records):
        if lid in latest and latest[lid][0] >= at:
            continue
        p = parse(raw, codes)
        if p is not None:
            latest[lid] = (at, *p)
    return _frame(latest), codes


def expand(t: pd.DataFrame, codes: dict[str, Codes]) -> pd.DataFrame:
    """One 0/1 int8 column per code in place of the masks."""
    cols = {}
    for k, c in codes.items():
        m = t.pop(f"mask_{k}").to_numpy(object)
        for code, b in sorted(c.bit.items()):
            cols[f"{k}:{code}"] = np.fromiter(
                ((x >> b) & 1 for x in m), dtype=np.int8, count=len(m)
            )
    t = pd.concat([t, pd.DataFrame(cols, index=t.index)], axis=1)
    amen = [c for c in t.columns if c.split(":")[0] in ("amen", "parking", "storage")]
    feat = [c for c in t.columns if c.startswith("feat:")]
    t["states_amenities"] = (t[amen].sum(axis=1) > 0).astype(np.int8)
    t["states_features"] = (t[feat].sum(axis=1) > 0).astype(np.int8)
    return t


def main(argv=None) -> None:
    """Write OUT_DIR/listing-codes.parquet and its provenance."""
    argv = argv or sys.argv[1:]
    out = Path(argv[0])
    records = Path(argv[1]) if len(argv) > 1 else RECORDS
    out.mkdir(parents=True, exist_ok=True)
    t, codes = scan(records)
    t = expand(t, codes)
    t.to_parquet(out / "listing-codes.parquet")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    prov = {
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "records": str(records),
        "listings": len(t),
        "codes": {k: sorted(c.bit) for k, c in codes.items()},
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(len(t), "listings;", {k: len(c.bit) for k, c in codes.items()})


if __name__ == "__main__":
    main()
