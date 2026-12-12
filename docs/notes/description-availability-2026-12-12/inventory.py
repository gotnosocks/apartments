"""Audit the existing evidence flag. Do not transfer evidence between listings."""

import csv
from pathlib import Path
import sys

import duckdb

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from snapshot import DATA, FILES, OUT as CACHE

HERE = Path(__file__).resolve().parent
OUT = Path("output/descriptions")
DB = dict(threads=2, memory_limit="1100MB", preserve_insertion_order=False)
BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)


def inventory(c):
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{OUT}/spill'")
    rows = []
    for tag in ("fit", "archive"):
        path = DATA / f"records-{FILES[tag][2]}.parquet"
        c.sql(f"""create temp table {tag} as select listing_id,response_id,
             coalesce(length(lower(txt)),0)<=20 as sparse,coalesce(length(trim(txt)),0) as chars,
             coalesce(length(photos),0) as photos,coalesce(length(plans),0) as plans
             from '{CACHE}/{tag}.parquet'""")
        count, sparse, empty, nophoto = (
            c.sql(f"""select count(*),countif(sparse),countif(chars=0),
            countif(sparse and photos=0) from {tag}""").fetchone()
        )
        print(tag, count, sparse, empty, nophoto, flush=True)
        # Compare distinct record versions using the latest collection convention.
        c.sql(f"""create temp table times as select f.listing_id,f.response_id,r.response_id as other,
             greatest(r.collected_at,r.last_collected_at) as captured
             from '{path}' r join {tag} f using(listing_id) where f.sparse""")
        c.sql("""create temp table matched as select listing_id,max(captured) as last,
            max(captured) filter(where response_id=other) as chosen,count(*) as versions from times group by 1""")
        assert c.sql(
            "select count(*), countif(chosen is null or chosen <> last) from matched"
        ).fetchone() == (sparse, 0)
        later = c.sql(f"""with versions as (
           select m.listing_id,m.last,greatest(r.collected_at,r.last_collected_at) as t,
              coalesce(length(lower(json_extract_string(raw_listing_json,'$.description'))),0) as nchars
           from '{path}' r join matched m using(listing_id) where versions>1),
           results as (select listing_id,max(nchars) filter(where t<last) as longest,
             max(nchars) filter(where t=last) as tied from versions group by 1)
           select count(*),countif(longest>20),countif(longest>=150),countif(tied>20) from results""").fetchone()
        print(tag, later, flush=True)
        rows.append([tag, count, sparse, empty, nophoto, *later])
        c.sql("drop table matched")
        c.sql("drop table times")
    for label, query in {
        "overlap": """select count(*),countif(f.sparse),countif(f.sparse and not a.sparse),
                countif(not f.sparse and a.sparse) from fit f join archive a using(listing_id)""",
        "flag": f"""select count(*),countif(f.sparse is distinct from not b.description_known)
                from fit f join '{BASE}/rows.parquet' b using(listing_id)""",
    }.items():
        print(label, c.sql(query).fetchone(), flush=True)
    with (HERE / "inventory.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "snapshot",
                "rows",
                "sparse",
                "blank",
                "sparse_no_photo",
                "sparse_multiversion",
                "prior_longer_than_20",
                "prior_at_least_150",
                "tie_longer_than_20",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as db:
        inventory(db)
