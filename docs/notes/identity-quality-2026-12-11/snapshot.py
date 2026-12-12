"""Local, rent-free evidence cache. Keep captures and derived review packets out of git."""

import argparse
from pathlib import Path
import duckdb

OUT = Path("output/identity")
ROOT = Path("/data1/apartments")
DATA = ROOT / "pipeline/datasets"
BASE = (
    ROOT
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
DB = dict(threads=3, memory_limit="2500MB", preserve_insertion_order=False)
FILES = {
    "archive": ("909cb2223723d2e6", "890e28b70fe742ba", "8a255525ad4ad399"),
    "fit": ("46c28a792e87f72e", "096b2a43d57b2fac", "70586b3678ef518d"),
}


def setup(c):
    OUT.mkdir(exist_ok=True, parents=True)
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{OUT}/spill'")


def cache(tag):
    rows, ads, records = FILES[tag]
    out = OUT / f"{tag}.parquet"
    if out.exists():
        raise FileExistsError(out)
    with duckdb.connect(config=DB) as c:
        setup(c)
        # Identical captures are compacted. Their response_id can be the first
        # answer to carry a payload, even if the ads table cites a later answer.
        c.sql(f"""create temp table chosen as
            select listing_id, arg_max(response_id,struct_pack(
                t:=greatest(collected_at,last_collected_at),id:=response_id)) response_id
            from '{DATA}/records-{records}.parquet'
            semi join (select listing_id::bigint listing_id from '{DATA}/ads-{ads}.parquet' where in_rows)
            using(listing_id) group by listing_id""")
        c.sql(f"""copy (with t as (
           select r.listing_id::varchar listing_id, r.response_id,
           json_extract_string(raw_listing_json,['$.description','$.propertyId',
             '$.propertyDetails.address.displayUnit','$.propertyDetails.roomCount',
             '$.listingSource.sourceType','$.media.photos','$.media.floorPlans',
             '$.propertyDetails.features','$.propertyDetails.address.street',
             '$.propertyDetails.address.zipCode']) j
           from '{DATA}/records-{records}.parquet' r semi join chosen using(listing_id,response_id))
          select listing_id,response_id,j[1] as txt,j[2] as property_id,j[3] display_unit,
          try_cast(j[4] as float) as rooms,j[5] as source_type,
          json_extract_string(j[6],'$[*].key') as photos,
          json_extract_string(j[7],'$[*].key') as plans,
          j[8] as features,j[9] as street,j[10] as zip_code
          from t) to '{out}.tmp' (format parquet,compression zstd)""")
        n, ids, np, nf = (
            c.sql(f"""select count(*),count(distinct listing_id),countif(len(photos)>0),
          countif(len(plans)>0) from read_parquet('{out}.tmp')""").fetchone()
        )
        print(tag, n, ids, np, nf, flush=True)
        if (
            not n
            == ids
            == c.sql(f"select count(*) from '{DATA}/rows-{rows}.parquet'").fetchone()[0]
        ):
            raise ValueError("latest capture coverage mismatch")
        Path(f"{out}.tmp").rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=FILES)
    cache(parser.parse_args().tag)
