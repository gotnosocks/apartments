"""Extend the strict research split with eligible closed ads and matching input snapshots."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rentfrontier import unit_features as uf
from project import BASE, DB, OUT, PIN, b0data, verify

NAME = "rentfrontier.building_zones_unit.SNAPSHOT"
CODES = "rentfrontier.building_zones_kitchen_sink.CODES"
AMEN = "rentfrontier.building_zones_floor_asof.AMENITIES"
TRIAL = BASE.parent / "b0-46c28a792e87f72e-mbq-roof-history-1212"


def extend(source, extra, path):
    """Leave the incumbent rows first. Check both parts after writing."""
    f = pq.ParquetFile(source)
    schema = f.schema_arrow
    extra = extra.select(schema.names).cast(schema)
    with pq.ParquetWriter(path, schema, compression="zstd") as w:
        for b in f.iter_batches():
            w.write_batch(b)
        w.write_table(extra)
    out = pq.ParquetFile(path)
    assert out.metadata.num_rows == f.metadata.num_rows + len(extra)
    reader = out.iter_batches()
    # Arrow joins the final short batch with the new records.
    for a in f.iter_batches():
        b = next(reader)
        assert a.equals(b.slice(0, len(a)))
    tail = pa.Table.from_batches([b.slice(len(a)), *reader])
    assert tail.equals(extra)
    return b0data.sha256(path)


def features(c, inputs, raw):
    codes = Path(inputs[CODES])
    for file in (codes, Path(inputs[AMEN]) / "amenities.parquet"):
        count = c.sql(f"""select count(*),count(distinct listing_id) from '{file}'
                        semi join ids using(listing_id)""").fetchone()
        assert count == (7305, 7305), count
    # The as-of design takes only laundry and dishwasher from this snapshot.
    # Generate size fields too with the standard within-building fills and
    # the bedroom medians of the combined pipeline table.
    c.read_parquet(str(raw)).create_view("pipeline_input")
    fields = c.sql("""select listing_id, building, page, bedrooms, square_feet, building_floor_count,laundry_type
             from pipeline_input semi join
             (select building from pipeline_input semi join ids using(listing_id)) using(building)
             order by listing_id""").df()
    dw = uf.dishwashers_from_codes(codes)
    values = uf.unit_table(fields, dw)
    lo, hi = uf.SQFT_RANGE
    med = dict(
        c.sql(f"""select least(bedrooms,4),median(square_feet) from pipeline_input
                      where square_feet between {lo} and {hi} group by 1""").fetchall()
    )
    ratio = values.sqft / fields.bedrooms.clip(upper=4).map(med)
    values["log_size_rel"] = np.log(ratio).clip(-uf.CLIP, uf.CLIP).fillna(0.0)
    c.register("features", values)
    units = Path(inputs[NAME]) / "unit_features.parquet"
    n, diff = (
        c.sql(f"""select count(*),countif(u.dishwasher is distinct from f.dishwasher
        or u.laundry is distinct from f.laundry) from features f join '{units}' u using(listing_id)""").fetchone()
    )
    print("existing feature controls", n, diff, flush=True)
    assert diff == 0 and n > 10000 and len(values) == n + 7305
    return c.sql(
        """select * from features semi join ids using(listing_id) order by listing_id"""
    ).to_arrow_table()


def build(proj, out):
    if out.exists():
        raise FileExistsError(out)
    verify(proj)
    assert b0data.sha256(BASE / "rows.parquet") == PIN
    meta = json.loads((BASE / "manifest.json").read_text())
    inputs = json.loads((BASE / "inputs.json").read_text())
    original = Path(meta["build"]["rows"]["path"])
    assert b0data.sha256(original) == meta["build"]["rows"]["sha256"]
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        duckdb.connect(config=DB) as c,
    ):
        dest = Path(tmp) / "new"
        dest.mkdir()
        snap = dest / "units"
        snap.mkdir()
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{tmp}/spill'")
        c.sql(
            f"""create temp table ids as select listing_id from read_csv('{OUT}/eligible.csv',all_varchar=true)"""
        )
        assert c.sql(
            "select count(*),count(distinct listing_id) from ids"
        ).fetchone() == (7305, 7305)

        def selected(source):
            t = c.sql(
                f"select * from '{source}' semi join ids using(listing_id) order by listing_id"
            ).to_arrow_table()
            assert len(t) == pc.count_distinct(t["listing_id"]).as_py() == 7305
            return t

        rows = selected(proj / "model/rows.parquet")
        assert not pc.any(rows["open"]).as_py()
        rows = rows.append_column("carried_heldout", pa.array([False] * len(rows)))
        ads = selected(proj / "subset/rows.parquet")
        assert ads["listing_id"].to_pylist() == rows["listing_id"].to_pylist()
        merged = dest / "pipeline.parquet"
        raw_hash = extend(original, ads, merged)
        extra = features(c, inputs, merged)
        old_units = Path(inputs[NAME])
        unit_hash = extend(
            old_units / "unit_features.parquet", extra, snap / "unit_features.parquet"
        )
        shutil.copyfile(old_units / "truck.parquet", snap / "truck.parquet")
        old_rows = [k for k, v in inputs.items() if v == str(original)]
        assert len(old_rows) == 3
        for k in old_rows:
            inputs[k] = str(out / merged.name)
        inputs[NAME] = str(out / "units")
        (dest / "inputs.json").write_text(json.dumps(inputs, indent=2))
        digest = extend(BASE / "rows.parquet", rows, dest / "rows.parquet")
        meta["restoration"] = dict(
            source=str(BASE),
            source_hash=PIN,
            original_build=meta["build"].copy(),
            added=len(rows),
            unit_features_sha256=unit_hash,
            eligible_sha256=b0data.sha256(OUT / "eligible.csv"),
            projection=b0data.sha256(proj / "model/rows.parquet"),
            code=b0data.sha256(Path(__file__)),
        )
        meta["build"]["rows"] = dict(path=str(out / merged.name), sha256=raw_hash)
        meta.update(rows_sha256=digest, rows=meta["rows"] + len(rows))
        meta["market"]["inputs"] = inputs
        for key in meta["flags"]:
            meta["flags"][key] += pc.sum(rows[key]).as_py() or 0
        for item in pc.value_counts(rows["latest_day_how"]).to_pylist():
            k = item["values"]
            meta["latest_day_how"][k] = (
                meta["latest_day_how"].get(k, 0) + item["counts"]
            )
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(meta["rows"], digest, raw_hash, unit_hash, flush=True)
        dest.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("projection", type=Path)
    build(p.parse_args().projection.resolve(), TRIAL)
