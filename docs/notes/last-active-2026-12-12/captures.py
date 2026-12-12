"""Select two records per transition from a pinned export. Keep raw pairs private."""

import argparse
from pathlib import Path
import sys

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from snapshot import DATA, FILES

OUT = Path("output/active")
EXPECTED = {"fit": 13378, "archive": 16313}


def extract(tag, database):
    dest = OUT / f"{tag}.parquet"
    if dest.exists():
        raise FileExistsError(dest)
    OUT.mkdir(parents=True, exist_ok=True)
    ads = DATA / f"ads-{FILES[tag][1]}.parquet"
    records = DATA / f"records-{FILES[tag][2]}.parquet"
    with duckdb.connect(
        str(database), read_only=True, config={"memory_limit": "750MB", "threads": 2}
    ) as db:
        assert (
            db.sql("""select count(*) from (select listing_id,fetched from ads.answers
            where outcome='record' group by all having count(*)>1)""").fetchone()[0]
            == 0
        )
        pairs = (
            db.sql(f"""with v as (
           select listing_id, max(fetched) filter(status='ACTIVE') at_active, max(fetched) last_at,
            arg_max(record_sha256,fetched) filter(status='ACTIVE') active_sha,
            arg_max(record_sha256,fetched) last_sha, arg_max(status,fetched) last_status
           from ads.answers where outcome='record' group by 1 having at_active<last_at)
           select v.listing_id,epoch(at_active) active_at,epoch(last_at) last_at,
              active_sha,last_sha,last_status,a.status,a.in_rows,a.building,a.bedrooms
           from v left join '{ads}' a on v.listing_id::varchar=a.listing_id
           order by v.listing_id""")
            .to_arrow_table()
            .to_pylist()
        )
    assert len(pairs) == EXPECTED[tag]
    wanted = {}
    for r in pairs:
        assert r["status"] == r["last_status"] and r["active_sha"] != r["last_sha"]
        for key in ["active", "last"]:
            wanted[r["listing_id"], r[key + "_sha"]] = (r, key)
    assert len(wanted) == 2 * len(pairs)
    file = pq.ParquetFile(records, pre_buffer=False)
    columns = [
        "listing_id",
        "record_sha256",
        "collected_at",
        "last_collected_at",
        "raw_listing_json",
    ]
    for batch in file.iter_batches(columns=columns, batch_size=2048):
        for i, pair in enumerate(
            zip(batch[0].to_pylist(), batch[1].to_pylist(), strict=True)
        ):
            target = wanted.pop(pair, None)
            if target is None:
                continue
            r, key = target
            at = max(
                t for t in (batch[2][i].as_py(), batch[3][i].as_py()) if t is not None
            )
            assert abs(at - r[key + "_at"]) < 0.00001
            r[key + "_raw"] = batch[4][i].as_py()
    assert not wanted
    temp = dest.with_suffix(".tmp")
    with pq.ParquetWriter(
        temp, pa.Table.from_pylist(pairs[:1024]).schema, compression="zstd"
    ) as writer:
        for i in range(0, len(pairs), 1024):
            writer.write_table(
                pa.Table.from_pylist(pairs[i : i + 1024], schema=writer.schema)
            )
    temp.rename(dest)
    print(tag, len(pairs), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=FILES)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    extract(args.tag, args.database)
