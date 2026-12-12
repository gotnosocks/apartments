"""Direct model inputs exposed to a change in capture. No predictions or price fields."""

from collections import Counter, defaultdict
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from rentfrontier import b0fractional, fractional_beds
from measure import HERE, OUT, features

RUN = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-carried-5bf51bd4-mbq-clock-cut-1212"
)
NAMES = (
    "ad:log1p_photos",
    "ad:floorplan",
    "ad:bed_text_smaller",
    "flag:income_restricted",
    "flag:shared_space",
)


def extract(raw, beds):
    doc = json.loads(raw)
    f = features(raw, doc, beds)
    text = doc.get("description") or ""
    if (
        f["bed_text"] is None
        and not any(f[k] for k in ("bed_text_more", "bed_text_fewer", "bed_flex_at"))
        and re.search(b0fractional.PREFILTER, text, re.ASCII)
    ):
        f["bed_text_fewer"] = fractional_beds.stated_half(text, beds) is not None
    return (
        f["photos"],
        f["floorplans"] > 0,
        f["bed_text_fewer"] or f["bed_flex_at"],
        f["income"],
        f["shared"],
    )


def sample(run):
    dataset = Path(json.loads((run / "result.json").read_text())["dataset"])
    codes = json.loads((dataset / "inputs.json").read_text())[
        "rentfrontier.building_zones_kitchen_sink.CODES"
    ]
    with np.load(run / "posterior.npz") as arrays:
        assert set(NAMES) <= set(arrays["names"])
    with duckdb.connect(config={"memory_limit": "600MB", "threads": 2}) as db:
        # Match the stored pointers, not a reconstituted sample of current listings.
        rows = db.sql(f"""
          with selected as (
            select d.listing_id, d.bedrooms, d.open, d.carried_heldout,
                d.bed_text_fewer or d.bed_flex_at smaller, d.income_restricted_v2 income,
                d.shared_space_v2 shared
            from '{dataset}/rows.parquet' d semi join '{OUT}/fit.parquet' a
            on d.listing_id=a.listing_id::varchar)
          select listing_id::bigint, bedrooms, open, carried_heldout, photos,
             floorplans>0, smaller, income, shared from selected left join '{codes}' using(listing_id)
        """).fetchall()
    matched = {k: v for k, *v in rows}
    assert len(matched) == len(rows) == 11262
    return matched


def report():
    matched = sample(RUN)
    groups = defaultdict(Counter)
    for batch in pq.ParquetFile(OUT / "fit.parquet", pre_buffer=False).iter_batches(
        batch_size=128
    ):
        for r in batch.to_pylist():
            record = matched.pop(r["listing_id"], None)
            if record is None:
                continue
            beds, opened, held, *stored = record
            assert not opened or held
            group = "open" if opened else "closed_test" if held else "train"
            old = extract(r["active_raw"], beds)
            new = extract(r["last_raw"], beds)
            assert tuple(stored) == new, (r["listing_id"], stored, new)
            counts = groups[group]
            counts["ads"] += 1
            counts["any"] += int(old != new)
            counts["photo_only"] += int(old[0] != new[0] and old[1:] == new[1:])
            counts["fewer_photos"] += int(old[0] > new[0])
            counts["lost_all_photos"] += int(old[0] > 0 and not new[0])
            counts["plan_lost"] += int(old[1] and not new[1])
            for name, a, b in zip(NAMES, old, new, strict=True):
                counts[name] += int(a != b)
    assert not matched
    return groups


if __name__ == "__main__":
    output = json.dumps(report(), indent=2, sort_keys=True)
    print(output)
    (HERE / "exposure.json").write_text(output + "\n")
