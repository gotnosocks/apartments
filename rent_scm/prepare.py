"""Reconstruct a narrow listing panel from one immutable SQLMesh export and its API records."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb

SNAPSHOT = "e6deb79ae55ebdd2"
ROOT = Path("/data1/apartments/pipeline/datasets")
WORK = Path("data/model/scm")


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Snapshot hash mismatch for {path}")


def manifest(root: Path, snapshot: str) -> dict:
    with (root / "catalog.ndjson").open() as f:
        matches = [
            d
            for d in map(json.loads, f)
            if d["rows"]["sha256"].startswith(snapshot) and d.get("records")
        ]
    if (
        not matches
        or len(
            {
                (d["rows"]["sha256"], d["records"]["sha256"], d["buildings"]["version"])
                for d in matches
            }
        )
        != 1
    ):
        raise ValueError("Need one unambiguous rows / records / buildings snapshot")
    return matches[-1]


# Text is retrospective. Only pre-period fee markers define policy exposure.
# Physical description proxies are separated so they can be excluded as a block.
TEXT = {
    "no_fee": r"\bno[ -]*(?:brokers?['’s]*[ -]*)?fees?\b|\bowner pays (?:the )?(?:broker|fee)",
    "fee": r"\b(?:broker['’s]* |brokerage )fee (?:applies|required|due)|\b(?:tenant|renter) pays (?:the )?broker|\b(?:there is |has )a broker['’s]* fee",
    "reno": r"\b(?:renovat|gut rehab|brand new|newly remodel|new construction)",
    "luxury": r"\b(?:luxur|high.end|designer|state.of.the.art|top.of.the.line)",
    "outside": r"\b(?:terrace|balcon|private (?:patio|garden|roof|deck|outdoor|yard|backyard))",
    "loft": r"\b(?:loft|mezzanine|soaring ceiling|double height)",
    "duplex": r"\b(?:duplex|triplex|townhouse|brownstone)",
    "basement": r"\b(?:basement|garden level|lower level|ground floor|first floor|1st floor)",
    "flex": r"\b(?:flex|convertible|converts|railroad|pressurized|can be converted|junior (?:one|1|four|4))",
    "sublet": r"\b(?:lease (?:break|assignment|takeover)|sublet|short.term|roommate|lease transfer)",
    "regulated": r"\b(?:rent[ -]*(?:stabili|control)|income[ -]*(?:restrict|maximum|limit)|affordable housing|housing lottery)",
    "dishwasher": r"\b(?:dish[ -]*washer|d/w)\b",
    "view": r"\b(?:unobstructed|panoramic|skyline|river view|park view|water view)",
    "walkup": r"\bwalk[ -]*up\b",
    "penthouse": r"\b(?:penthouse|ph level)\b",
    "furnish": r"\b(?:fully furnished|furnished apartment|comes furnished)",
}


def attributes(db: duckdb.DuckDBPyConnection, records: Path, dest: Path) -> None:
    """Use the earliest captured answer per listing, which can postdate the ad by years."""
    columns = ", ".join(
        f"regexp_matches(txt, '{pat.replace(chr(39), chr(39) * 2)}') as {name}"
        for name, pat in TEXT.items()
    )
    # Extract a single JSON list per record. Discard free text before sorting.
    db.read_parquet(str(records)).create_view("records")
    db.execute(
        f"""
        copy (
        with fields as (
            select listing_id, collected_at, response_id,
             json_extract_string(raw_listing_json, ['$.description','$.propertyDetails.roomCount',
             '$.propertyDetails.features.list','$.propertyDetails.amenities.list']) as v
            from records where listing_type='rental'
        ), narrow as (
            select listing_id, collected_at, response_id, lower(coalesce(v[1], '')) as txt,
                try_cast(v[2] as float) as rooms, v[3] as feat, v[4] as amenities from fields
        ), flags as (
            select listing_id, collected_at, response_id, rooms, len(txt)>60 as described,
            contains(feat,'PRIVATE_OUTDOOR_SPACE') as private_out,
            contains(feat,'DISHWASHER') as dish,
            contains(feat,'WASHER_DRYER') as washer,
            contains(amenities,'GYM') as gym, contains(amenities,'POOL') as pool,
            {columns} from narrow
        )
        select * exclude(collected_at,response_id),to_timestamp(collected_at)::date as captured from flags
        qualify row_number() over(partition by listing_id order by collected_at,response_id)=1
        ) to ? (format parquet, compression zstd)
    """,
        [str(dest)],
    )


def build(
    db: duckdb.DuckDBPyConnection,
    rows: Path,
    ads: Path,
    buildings: list[Path],
    flags: Path,
    dest: Path,
) -> dict:
    db.read_parquet(str(ads)).create_view("ads")
    db.read_parquet(str(rows)).create_view("r")
    db.read_parquet([str(p) for p in buildings]).create_view("b")
    db.read_parquet(str(flags)).create_view("flags")
    # The single multi-borough tag in this snapshot is Upper West Side, Manhattan first.
    db.execute("""
        create temp table geo as
        with recent as (
            select building_id::bigint as bid,
            arg_max(record,(fetched,response_id)) as rec from b where outcome='record' group by 1
        )
        select bid, try_cast(rec->>'$.geoCenter.latitude' as float) as lat,
            try_cast(rec->>'$.geoCenter.longitude' as float) as lon,
            try_cast(rec->>'$.yearBuilt' as int) as built,
            try_cast(rec->>'$.residentialUnitCount' as int) as units,
            rec->>'$.type' as kind, rec->>'$.nyc.buildingClass' as class,
            try_cast(rec->>'$.nearby.transitStations[0].distance' as float) as transit
        from recent
    """)
    db.execute(
        """
        copy (
        with tagged as (
            select *, split_part(regions[1],'-',1) as boro from r
        ), panel as (
            select listing_id::bigint as listing_id, building_id::bigint as bid,
            dense_rank() over(order by split_unit)::integer as uid,
            price_at::date as day, boro, boro || '/' || neighbourhood as area,
            asking_rent as rent, latest_ask as net, latest_gross as gross,
            bedrooms::tinyint as beds, coalesce(full_baths + 0.5 * half_baths, bathrooms)::float as baths,
            square_feet::float as sqft, listed_floor::float as floor, building_floor_count::float as floors,
            floor_status, elevator, laundry_type as laundry, doorman_type as doorman, hvac_type as hvac,
            pet_policy as pets,
            regexp_extract(page, '/([^/]+)$',1) as label
            from tagged where boro in ('manhattan','brooklyn','queens')
        )
        select * exclude(label), regexp_extract(lower(label),'^[0-9]+([a-z]+)$',1) as line,
            starts_with(lower(label),'ph') as ph
        from panel left join geo using(bid) left join flags using(listing_id)
        join (select listing_id::bigint as listing_id,case when off_day>=first_day then off_day end as end_day
          from ads where in_rows) using(listing_id)
        order by day, listing_id
        ) to ? (format parquet, compression zstd)
    """,
        [str(dest)],
    )
    db.read_parquet(str(dest)).create_view("panel")
    audit = {}
    for name, query in {
        "source": "select split_part(regions[1],'-',1) region, count(*) n from r group by 1 order by 1",
        "panel": """select boro, count(*) n,count(distinct uid) apartments,count(distinct bid) buildings,
           count(distinct area) areas, min(day) first_date, max(day) last_date,
           count(sqft) with_size,count(lat) geocoded,count(described) with_record,
           countif(laundry is null) missing_laundry from panel group by 1 order by 1""",
        "tags": """select regions, neighbourhood, count(*) n from r where len(regions)>1 group by 1,2 order by 1,2""",
    }.items():
        result = db.execute(query)
        audit[name] = [
            dict(zip([c[0] for c in result.description], row, strict=True))
            for row in result.fetchall()
        ]
    expected = sum(
        r["n"]
        for r in audit["source"]
        if r["region"] in ("manhattan", "brooklyn", "queens")
    )
    total, unique, valid = db.execute(
        """select count(*),count(distinct listing_id),countif(day is not null and uid>0 and bid is not null and rent between 750 and 50000 and net>0) from panel"""
    ).fetchone()
    if not (total == unique == valid == expected and total > 0):
        raise ValueError(
            f"Failed panel checks: {total=} {unique=} {valid=} {expected=}"
        )
    return audit


def prepare(root: Path, snapshot: str, work: Path, export: Path | None) -> None:
    work.mkdir(exist_ok=True, parents=True)
    d = manifest(root, snapshot)
    buildings = [(export or Path(d["export"])) / p for p in d["buildings"]["files"]]
    for p, h in zip(buildings, d["buildings"]["files"].values(), strict=True):
        verify(p, h)
    rows, records = [root / d[k]["path"] for k in ("rows", "records")]
    ads = root / d["ads_file"]["path"]
    verify(ads, d["ads_file"]["sha256"])
    verify(rows, d["rows"]["sha256"])
    verify(records, d["records"]["sha256"])
    db = duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "2500MB",
            "preserve_insertion_order": False,
            "TimeZone": "UTC",
            "temp_directory": str(work / "tmp"),
        }
    )
    flags = (
        work
        / f"attributes-{d['records']['sha256'][:16]}-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]}.parquet"
    )
    if not flags.exists():
        print("Reading archived records", flush=True)
        partial = flags.with_suffix(".partial")
        attributes(db, records, partial)
        partial.rename(flags)
    print("Joining panel", flush=True)
    audit = build(db, rows, ads, buildings, flags, work / "panel.parquet")
    audit.update({k: d[k] for k in ("built", "code", "rows", "records", "ads_file")})
    audit["buildings_version"] = d["buildings"]["version"]
    (work / "audit.json").write_text(json.dumps(audit, default=str, indent=2) + "\n")
    print((work / "audit.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--snapshot", default=SNAPSHOT)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    prepare(args.root, args.snapshot, args.work, args.export)
