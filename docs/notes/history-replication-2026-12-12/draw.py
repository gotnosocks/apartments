"""Freeze a second set of closed relistings on the unmodified reference histories.

Prepare both research datasets locally. The model reads the mask with --split
carried. Nothing in the draw reads rents, model predictions or descriptions.
"""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rentfrontier.b0data import sha256

ROOT = Path("/data1/apartments/frontier")
FIRST = (
    ROOT / "runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
CONTROL = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-fractional-1211"
)
TRIAL = Path("/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-pieces-1212")
PAIR = (
    Path(
        "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-repeat-control-1212"
    ),
    Path(
        "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-repeat-pieces-1212"
    ),
)
OUT = Path("output/repeat")
SEED = "20261212-history-second-draw"
DB = dict(threads=2, memory_limit="2200MB", preserve_insertion_order=False)


def fingerprint(ids):
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def draw(c, n):
    """A unique latest day of a repeat history. Exclude any prior evaluation unit."""
    c.sql("set timezone='UTC'")
    c.sql("""create temp table eligible as
        with groups as (
          select building,unit_id,max(price_at) last_at from reference_rows
          group by 1,2 having count(*)>1 and not bool_or(open) and not bool_or(old)
          and max(price_at)<=(select max(price_at) from reference_rows)-interval 365 days
        )
        select r.audit_id,r.listing_id,r.building,r.unit_id,r.price_at
        from reference_rows r join groups g using(building,unit_id)
        where r.price_at=g.last_at
        qualify count(*) over(partition by building,unit_id)=1""")
    count = c.sql("select count(*) from eligible").fetchone()[0]
    if count < n:
        raise ValueError(f"only {count} eligible histories for {n} cases")
    c.sql(f"""create temp table chosen as select * from eligible
           order by md5('{SEED}:'||audit_id::varchar),audit_id limit {int(n)}""")
    return count


def assignments():
    first = json.loads((FIRST / "result.json").read_text())
    assert first["dataset_observations_sha256"] == sha256(CONTROL / "rows.parquet")
    with np.load(FIRST / "pred_scores.npz") as z:
        original = z["heldout"]
        listings = z["listing"]
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.register("prior", dict(listing_id=listings))
        c.sql(f"""create temp table reference_rows as
          select r.listing_id,r.audit_id,r.building,r.unit_id,r.price_at,r.open,
                 p.listing_id is not null as old
          from '{CONTROL}/rows.parquet' r left join prior p using(listing_id)""")
        size = c.sql("""select count(*),count(distinct audit_id),count(distinct listing_id),
                  countif(old),countif(open),countif(open and not old),
                  countif(unit_id is null or building is null or open is null or price_at is null)
                  from reference_rows""").fetchone()
        assert size == (2719218, 2719218, 2719218, 226320, 9981, 0, 0), size
        population = draw(c, 216339)
        # Independent chronology check. Every closed test ad has at least one
        # reference training ad and all training ads lie on strictly prior days.
        verified = c.sql("""select count(*) from (
            select e.audit_id from chosen e join reference_rows r using(building,unit_id)
            where r.audit_id<>e.audit_id group by e.audit_id
            having max(r.price_at::date)<min(e.price_at::date)
            and not bool_or(r.old or r.open))""").fetchone()[0]
        assert verified == 216339
        ids = c.sql("select audit_id from chosen order by audit_id").fetchnumpy()[
            "audit_id"
        ]
    frame = pq.read_table(
        CONTROL / "rows.parquet", columns=["audit_id", "listing_id", "open"]
    )
    opened = frame["open"].to_numpy()
    assert np.array_equal(frame["listing_id"].to_numpy()[original], listings)
    assert original.dtype == bool and not (opened & ~original).any()
    audit = frame["audit_id"].to_numpy()
    closed = pa.compute.is_in(frame["audit_id"], value_set=pa.array(ids)).to_numpy()
    assert not (closed & original).any() and closed.sum() == 216339
    held = opened | closed
    assert np.array_equal(held & original, opened)
    assert len(held) == 2719218 and held.sum() == original.sum()
    info = dict(
        salt=SEED,
        source_split="onefit",
        first_run=FIRST.name,
        algorithm="first n by salted MD5 of audit_id among disjoint latest closed repeats aged at least 365 days",
        eligible=population,
        closed=int(closed.sum()),
        open=int(opened.sum()),
        closed_sha256=fingerprint(ids),
        original_closed_sha256=fingerprint(audit[original & ~opened]),
        open_sha256=fingerprint(audit[opened]),
        mask_sha256=hashlib.sha256(held.tobytes()).hexdigest(),
    )
    return info, held, frame


def attach(src, out, info, held, frame):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((src / "manifest.json").read_text())
    assert meta["rows_sha256"] == sha256(src / "rows.parquet")
    raw = pq.ParquetFile(src / "rows.parquet")
    if "carried_heldout" in raw.schema_arrow.names:
        raise ValueError("dataset already carries a split")
    schema = raw.schema_arrow.append(
        pa.field("carried_heldout", pa.bool_(), nullable=False)
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        dest = Path(folder) / "dataset"
        dest.mkdir()
        target = dest / "rows.parquet"
        offset = 0
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for batch in raw.iter_batches():
                end = offset + len(batch)
                for key in frame.column_names:
                    assert batch.column(key).equals(
                        frame[key].slice(offset, len(batch)).combine_chunks()
                    )
                writer.write_batch(
                    batch.append_column(
                        schema.field("carried_heldout"), pa.array(held[offset:end])
                    )
                )
                offset = end
        assert offset == len(held)
        for a, b in zip(
            raw.iter_batches(), pq.ParquetFile(target).iter_batches(), strict=True
        ):
            assert a.equals(b.select(a.schema.names))
        assert np.array_equal(
            pq.read_table(target, columns=["carried_heldout"])[
                "carried_heldout"
            ].to_numpy(),
            held,
        )
        shutil.copyfile(src / "inputs.json", dest / "inputs.json")
        meta["replication"] = dict(
            info,
            source_rows_sha256=meta["rows_sha256"],
            builder_sha256=sha256(Path(__file__)),
        )
        meta["rows_sha256"] = sha256(target)
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        dest.rename(out)
    return meta["rows_sha256"]


if __name__ == "__main__":
    info, held, frame = assignments()
    print(info, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = frame.append_column("carried_heldout", pa.array(held))
    pq.write_table(
        table.filter(pa.array(held)), OUT / "assignment.parquet", compression="zstd"
    )
    hashes = [
        attach(src, out, info, held, frame)
        for src, out in zip((CONTROL, TRIAL), PAIR, strict=True)
    ]
    Path(__file__).with_name("assignment.json").write_text(
        json.dumps(dict(info, rows=hashes), indent=2) + "\n"
    )
    print(hashes, flush=True)
