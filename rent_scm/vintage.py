"""Replay six December days using the frozen pre-window archive and next-morning inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from . import parcel
from .prepare import ROOT, SNAPSHOT, WORK, build, manifest, verify

# 5 December afternoon, followed by the early morning reports of December 7 to 12.
EDITIONS = (
    "46c28a792e87f72e",
    "fadfe1cc6100fd44",
    "77dbfaf1a7675735",
    "cc72a969e4988ba3",
    "70562b97a5e63e82",
    "909cb2223723d2e6",
    SNAPSHOT,
)
DAY0 = "2026-12-06"


def verified_file(path: Path, digest: str, cache: Path | None) -> None:
    """Reuse an expensive local hash only while the same file is unchanged."""
    if cache is None:
        verify(path, digest)
        return
    seen = json.loads(cache.read_text()) if cache.exists() else {}
    key = str(path.resolve())
    info = path.stat()
    identity = [
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        digest,
    ]
    if seen.get(key) == identity:
        return
    verify(path, digest)
    if path.stat().st_ctime_ns != info.st_ctime_ns:
        raise ValueError(f"File changed during verification: {path}")
    seen[key] = identity
    temp = cache.with_suffix(".partial")
    temp.write_text(json.dumps(seen, indent=2) + "\n")
    temp.replace(cache)


def sources(root: Path, cache: Path | None = None) -> list[dict]:
    reports = [
        json.loads(line) for line in (root / "catalog.ndjson").read_text().splitlines()
    ]
    out = []
    for key in EDITIONS:
        official = manifest(root, key)
        item = min(
            (
                d
                for d in reports
                if d.get("records") and d["rows"]["sha256"].startswith(key)
            ),
            key=lambda d: d["built"],
        )
        if official["records"]["sha256"] != item["records"]["sha256"]:
            raise ValueError("Conflicting archive histories")
        for data in ("rows", "ads_file", "records"):
            verified_file(root / item[data]["path"], item[data]["sha256"], cache)
        out.append(item)
        print("Verified", item["built"], flush=True)
    return out


def combine(
    db: duckdb.DuckDBPyConnection, root: Path, reports: list[dict], tmp: Path
) -> None:
    """Retain the first assigned cohort when a later export changes an ad's start day."""
    dates = []
    for i, d in enumerate(reports):
        for prefix, key in [("r", "rows"), ("a", "ads_file"), ("v", "records")]:
            db.read_parquet(str(root / d[key]["path"])).create_view(f"{prefix}{i}")
        test = (
            f"price_at::date < date '{DAY0}'"
            if i == 0
            else f"price_at::date = date '{DAY0}'+{i - 1}"
        )
        dates.append(
            f"select listing_id::bigint as listing_id, {i} as cohort from r{i} where {test}"
        )
    db.sql(f"""create temp table vintage_ids as
        select listing_id,min(cohort) as cohort from ({" union all ".join(dates)}) group by 1""")
    outputs = {}
    for key, cols in [
        (
            "r",
            """r.listing_id,building_id,split_unit,price_at,regions,neighbourhood,
                asking_rent,latest_ask,latest_gross,bedrooms,full_baths,half_baths,
                bathrooms,square_feet,listed_floor,building_floor_count,floor_status,
                elevator,laundry_type,doorman_type,hvac_type,pet_policy,page""",
        ),
        ("a", "r.listing_id, r.in_rows, r.first_day, r.off_day"),
    ]:
        parts = []
        for i in range(len(reports)):
            # Use only the immutable version supplying this ad's cohort.
            parts.append(f"""select {cols} from {key}{i} r
                semi join (select listing_id from vintage_ids where cohort={i}) v
                on r.listing_id::bigint=v.listing_id""")
        outputs[key] = tmp / f"{key}.parquet"
        db.execute(
            f"""copy ({" union all by name ".join(parts)})
                       to ? (format parquet, compression zstd)""",
            [str(outputs[key])],
        )
    db.read_parquet(str(outputs["r"])).create_view("all_rows")
    db.sql("""create temp table building_dates as
        select r.building_id::bigint as bid,min(cohort) as cohort
        from all_rows r join vintage_ids v on v.listing_id=r.listing_id::bigint group by 1""")


def available(
    db: duckdb.DuckDBPyConnection, work: Path, folder: Path, tmp: Path
) -> list[dict]:
    """Only reuse flags if the earliest archived answer has the identical source digest."""
    parts = []
    for i in range(len(EDITIONS)):
        parts.append(f"""select listing_id,record_sha256,collected_at,response_id
             from v{i} semi join (select listing_id from vintage_ids where cohort={i}) using(listing_id)
             where listing_type='rental'""")
    db.sql(f"""create temp table source_hash as
        select listing_id,arg_min(record_sha256,(collected_at,response_id)) as h
        from ({" union all ".join(parts)}) group by 1""")
    db.sql(f"""create temp table latest_hash as select listing_id,
        arg_min(record_sha256,(collected_at,response_id)) as h
        from v{len(EDITIONS) - 1} where listing_type='rental' group by 1""")
    db.sql("""create temp table verified as
        select listing_id from source_hash join latest_hash using(listing_id,h)""")
    flags = list(
        work.glob(
            "attributes-"
            + json.loads((work / "audit.json").read_text())["records"]["sha256"][:16]
            + "-*.parquet"
        )
    )
    if len(flags) != 1:
        raise ValueError("Need exactly one matching flag table")
    db.read_parquet(str(flags[0])).create_view("oldflags")
    db.read_parquet(str(work / "interior.parquet")).create_view("interior")
    db.execute(
        """copy (select * from oldflags semi join verified using(listing_id))
                  to ? (format parquet,compression zstd)""",
        [str(tmp / "flags.parquet")],
    )
    db.execute(
        """copy (select v.listing_id,f.* exclude(listing_id) from vintage_ids v
                   left join (select * from interior semi join verified using(listing_id)) f using(listing_id))
                  to ? (format parquet,compression zstd)""",
        [str(folder / "interior.parquet")],
    )
    return (
        db.sql("""select cohort,count(*) as all_regions,countif(q.listing_id is not null) as same_first_record
                   from vintage_ids v left join verified q using(listing_id) group by 1 order by 1""")
        .df()
        .astype(int)
        .to_dict("records")
    )


def buildings(db: duckdb.DuckDBPyConnection, editions: list[dict], tmp: Path) -> None:
    seen = {}
    for i, d in enumerate(editions):
        for name, digest in d["buildings"]["files"].items():
            path = Path(d["export"]) / name
            if str(path) not in seen:
                verify(path, digest)
                seen[str(path)] = (i, digest)
            elif seen[str(path)][1] != digest:
                raise ValueError("Building file changed in place")
    db.register(
        "timestamps",
        pd.DataFrame([dict(filename=k, known=v[0]) for k, v in seen.items()]),
    )
    db.read_parquet(list(seen), filename=True).create_view("records")
    # Constrain all metadata to the edition that first introduced the building.
    db.execute(
        """copy (
        with b as (
          select building_id::bigint as building_id, fetched,response_id,outcome,
            json_transform(record,'{"address":{"street":"VARCHAR"},
              "geoCenter":{"latitude":"DOUBLE","longitude":"DOUBLE"},
              "yearBuilt":"INTEGER","residentialUnitCount":"INTEGER","type":"VARCHAR",
              "nyc":{"buildingClass":"VARCHAR"},"nearby":{"transitStations":[{"distance":"DOUBLE"}]}}') as rec
          from records join timestamps using(filename)
          join building_dates d on d.bid=building_id::bigint and known<=d.cohort
          where outcome='record'
        )
        select * exclude(rec), to_json(rec) as record from b
        qualify row_number() over(partition by building_id order by fetched desc,response_id desc)=1
    ) to ? (format parquet,compression zstd)""",
        [str(tmp / "buildings.parquet")],
    )


def prepare(work: Path, root: Path, pluto: Path) -> None:
    folder = work / "vintage"
    folder.mkdir(exist_ok=True)
    reports = sources(root, folder / "verified.json")
    audit = {
        "editions": [
            {k: d[k] for k in ("built", "rows", "records", "ads_file")} for d in reports
        ]
    }
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch)
        db = duckdb.connect(
            config={
                "memory_limit": "1000MB",
                "threads": 2,
                "TimeZone": "UTC",
                "temp_directory": str(tmp / "db"),
                "preserve_insertion_order": False,
            }
        )
        combine(db, root, reports, tmp)
        audit["availability"] = available(db, work, folder, tmp)
        print(audit["availability"], flush=True)
        for table in ("source_hash", "latest_hash", "verified", "vintage_ids"):
            db.sql(f"drop table {table}")
        buildings(db, reports, tmp)
        audit["sample"] = build(
            db,
            tmp / "r.parquet",
            tmp / "a.parquet",
            [tmp / "buildings.parquet"],
            tmp / "flags.parquet",
            folder / "panel.parquet",
        )
        audit["daily"] = (
            db.sql("""select day,count(*) as n,count(lat) as geocoded,
            countif(captured<=day+1) as captured_by_next_day,count(described) as verified
            from panel where day>='2026-12-06' group by day order by day""")
            .df()
            .to_dict("records")
        )
        print(audit["daily"])
        db.close()
        parcel.build(folder, root, pluto, None, tmp / "buildings.parquet")
    (folder / "audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pluto", type=Path, default=parcel.PLUTO)
    args = parser.parse_args()
    prepare(args.work, args.root, args.pluto)
