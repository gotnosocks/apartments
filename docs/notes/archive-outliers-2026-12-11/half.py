"""Independent candidate screen for ads whose copy states fractional bedrooms."""

from sample import DB, OUT, DATA, BASE
import argparse
from pathlib import Path
import math
from rentfrontier import b0bedtext
from rentfrontier.fractional_beds import stated_half
import duckdb
import json
import numpy as np

# The coarse prefilter is part of the registered screen. HTML entities and some
# hyphens can be read by stated_half but do not pass this raw-string prefilter.
PREFILTER = r"(?i)\b[0-5]\s*(?:\.5|1/2|½)\s*[- ]?(?:bed|br|bd)"


def select_candidates(db, path, rows, archive):
    db.sql(f"""create temp table latest as select listing_id,
        arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) as chosen
        from '{path}' where greatest(collected_at,last_collected_at) is not null group by listing_id""")
    extra = (
        "year(price_at) yr"
        if archive
        else "bed_text,bed_flex_at,bed_text_fewer,bed_text_more"
    )
    db.sql(f"""create temp table candidates as with selected as (
        select listing_id::varchar as listing_id,json_extract_string(raw_listing_json,'$.description') txt
        from '{path}' r semi join latest l on l.listing_id=r.listing_id and r.response_id=l.chosen)
        select listing_id,txt,bedrooms,{extra},md5_number_lower(building)%2 as fold
        from selected join '{rows}' using(listing_id) where regexp_matches(txt,'{PREFILTER}')""")
    n, distinct = db.sql(
        "select count(*),count(distinct listing_id) from candidates"
    ).fetchone()
    assert n == distinct


def uncoded(text: str, bedrooms: float) -> bool:
    if stated_half(text, bedrooms) is None:
        return False
    old = b0bedtext.code(*b0bedtext.read(text), bedrooms)
    return math.isnan(old["bed_text"]) and not any(
        old[k] for k in b0bedtext.COLUMNS[1:]
    )


def by_year(db):
    db.create_function("uncoded", uncoded)
    db.sql(
        "create temp table matches as select listing_id from candidates where uncoded(txt,bedrooms)"
    )
    db.sql(f"""copy (select yr,count(*) as total,count(m.listing_id) as marked,
        count(m.listing_id) filter(where stratum='low') as low,
        count(m.listing_id) filter(where stratum='high') as high,
        count(m.listing_id) filter(where stratum='sparse') as sparse
        from '{OUT}/current/screen.parquet' s left join matches m using(listing_id)
        group by yr order by yr) to '{OUT}/fractional-years.csv' (format csv,header)""")
    print(
        db.sql(
            f"select sum(marked),sum(low),sum(high),sum(sparse) from '{OUT}/fractional-years.csv'"
        ).fetchone()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    db = duckdb.connect(config=DB)
    db.sql("set timezone='UTC'")
    db.sql(f"set temp_directory='{OUT}/spill'")
    if args.archive:
        manifest = json.loads((OUT / "current/manifest.json").read_text())
        assert (
            Path(manifest["inputs"]["rows"]["path"]).name
            == "rows-909cb2223723d2e6.parquet"
        )
        select_candidates(
            db,
            DATA / "records-8a255525ad4ad399.parquet",
            DATA / "rows-909cb2223723d2e6.parquet",
            True,
        )
        by_year(db)
        raise SystemExit()
    fit = json.loads((BASE / "result.json").read_text())["dataset"]
    select_candidates(
        db, DATA / "records-70586b3678ef518d.parquet", f"{fit}/rows.parquet", False
    )
    db.sql(f"copy candidates to '{OUT}/fractional.parquet' (format parquet)")
    z = np.load(BASE / "pred_scores.npz")
    db.register(
        "h", dict(listing_id=z["listing"], cdf=z["cdf"], err=z["y"] - z["pred"])
    )
    print(
        db.sql(rf"""with bits as (select *,try_cast(regexp_extract(txt,'(?i)\b([0-5])\s*(?:\.5|1/2|½)\s*[- ]?(?:bed|br|bd)',1) as int)+1 as coded
    from '{OUT}/fractional.parquet' where fold=0)
    select coded=bedrooms, bed_flex_at or bed_text_fewer,count(*),count(cdf),countif(cdf<.01 or cdf>.99),median(err),median(abs(err)) from bits left join h using(listing_id) group by all""").fetchall()
    )
