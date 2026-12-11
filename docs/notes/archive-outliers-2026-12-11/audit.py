"""Exploratory checks, not labels or data exclusions. Run with .venv/bin/python."""

import json
from pathlib import Path

import duckdb
import numpy as np

out = Path("output/archive-audit")
out.mkdir(parents=True, exist_ok=True)
root = Path("/data1/apartments")
run = (
    root
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
)
ds = Path(json.loads((run / "result.json").read_text())["dataset"])
manifest = json.loads((ds / "manifest.json").read_text())
p = root / "pipeline/datasets/rows-909cb2223723d2e6.parquet"
db = duckdb.connect(
    config={"threads": 4, "memory_limit": "3GB", "preserve_insertion_order": False}
)
db.sql("set timezone='UTC'")
db.sql(f"set temp_directory='{out}/spill'")
db.sql(f"create view p as select * from '{p}'")
db.sql(f"create view f as select * from '{ds}/rows.parquet'")
db.sql(
    f"""create view m as select listing_id, months_free, square_feet from '{manifest["build"]["rows"]["path"]}'"""
)
with np.load(run / "pred_scores.npz") as z:
    db.register(
        "held",
        dict(listing_id=z["listing"], cdf=z["cdf"], error=np.abs(z["y"] - z["pred"])),
    )
# For each row remove its entire building's contribution to price ranks and ties.
db.sql("""create temp table ranks as with grp as (
select listing_id,year(price_at) yr,latest_ask,bedrooms,neighbourhood,building,
       count(*) over g - count(*) over b as peers,
       rank() over go - rank() over bo as cheaper,
       count(*) over (partition by neighbourhood,year(price_at),bedrooms,latest_ask)
       -count(*) over (partition by neighbourhood,year(price_at),bedrooms,building,latest_ask) as tied
from p
window g as (partition by neighbourhood,year(price_at),bedrooms),
       b as (partition by neighbourhood,year(price_at),bedrooms,building),
       go as (g order by latest_ask), bo as (b order by latest_ask))
select listing_id,yr,peers, (cheaper+0.5*tied)/nullif(peers,0) pct from grp""")
print(
    "coverage",
    db.sql(
        "select count(*),countif(peers>=100),countif(peers>=100 and pct<.01),countif(peers>=100 and pct>.99),min(yr),max(yr) from ranks"
    ).fetchall(),
    flush=True,
)


# Compare strictly earlier ads, excluding ties. Training histories only for the model check.
def compare(name, table, unit):
    db.sql(f"""create temp table {name} as
    with pieces as (select *,count(*) over(partition by building,{unit},price_at) nt from {table}
    where {unit} is not null), w as (
    select listing_id,bedrooms,full_baths,square_feet,nt,
    lag(bedrooms) over win prev_bed, lag(full_baths) over win prev_bath,
    lag(square_feet) over win prev_area, lag(nt) over win prev_nt
    from pieces window win as (partition by building,{unit} order by price_at,listing_id))
    select listing_id,nt=1 and prev_nt=1 as has_prior,
    nt=1 and prev_nt=1 and bedrooms<>prev_bed as bed_change,
    nt=1 and prev_nt=1 and bedrooms=prev_bed and full_baths<>prev_bath as bath_change,
    nt=1 and prev_nt=1 and square_feet>0 and prev_area>0 and greatest(square_feet/prev_area,prev_area/square_feet)>=1.3 as area_change
    from w""")


compare(
    "hist",
    "(select listing_id,building,split_unit,price_at,bedrooms,full_baths,square_feet from p)",
    "split_unit",
)
db.sql("""create temp table archive as
select p.listing_id,yr,peers,pct,has_prior,bed_change,bath_change,area_change,months_free>0 as concession,
       p.square_feet is null as missing_area
from p join ranks using(listing_id) left join hist using(listing_id)""")
db.sql("""create temp table model as with prior as (
select h.listing_id,t.bedrooms as prev_bed,t.full_baths as prev_bath,t.square_feet as prev_area,
       count(t.listing_id) over(partition by h.listing_id,t.price_at) as nt
from (select * from f semi join held using(listing_id)) h left join
(select f.*,m.square_feet from f anti join held using(listing_id) join m using(listing_id)) t
on h.building=t.building and h.unit_id=t.unit_id and t.price_at<h.price_at
qualify row_number() over(partition by h.listing_id order by t.price_at desc,t.listing_id desc)=1)
select f.listing_id,f.open,year(f.price_at) yr,cdf pct,error,nt=1 has_prior,
nt=1 and f.bedrooms<>prev_bed bed_change,
nt=1 and f.bedrooms=prev_bed and f.full_baths<>prev_bath bath_change,
nt=1 and square_feet>0 and prev_area>0 and greatest(square_feet/prev_area,prev_area/square_feet)>=1.3 as area_change,
months_free>0 concession, square_feet is null missing_area,
bed_text_fewer or bed_text_more as bedroom_text,bed_flex_at as flex,
income_restricted_v2 as restricted, rent_stabilized as stabilized,
bed_text_fewer or bed_flex_at as fewer_or_flex
from f join held using(listing_id) join m using(listing_id) join prior using(listing_id)""")
assert db.sql("select count(*) from model").fetchone()[0] == 226320
flags = [
    "true",
    "has_prior",
    "bed_change",
    "bath_change",
    "area_change",
    "concession",
    "missing_area",
]
for tbl, where in [
    ("archive", "peers>=100"),
    ("model", "true"),
    ("closed", "not open"),
    ("open", "open"),
]:
    source = "archive" if tbl == "archive" else "model"
    extra = (
        []
        if source == "archive"
        else [
            "bedroom_text",
            "flex",
            "fewer_or_flex",
            "restricted",
            "stabilized",
            "bed_change or bath_change",
            "(bed_change or bath_change) and not (bedroom_text or flex)",
            "bedroom_text or flex",
            "bed_change or bath_change or area_change",
            "bed_change or bath_change or area_change or bedroom_text or flex",
        ]
    )
    query = " union all ".join(
        f"""select '{flag}' as indicator,count(*) as n,countif(pct<.01) as low,countif(pct>.99) as high,
    round(100*countif(pct<.01 or pct>.99)/count(*),2) as extreme_pct from {source} where ({where}) and ({flag})"""
        for flag in flags + extra
    )
    db.sql(f"copy ({query}) to '{out}/{tbl}.csv' (header,format csv)")
    print(tbl, (out / f"{tbl}.csv").read_text(), flush=True)
db.sql(
    f"""copy (select yr,count(*) as total,countif(peers>=100) as supported,countif(peers>=100 and pct<.01) as low,countif(peers>=100 and pct>.99) as high from archive group by yr order by yr) to '{out}/years.csv' (header,format csv)"""
)
db.sql(
    f"""copy (select listing_id,yr,peers,pct,bed_change,bath_change,area_change,concession from archive where peers>=100 and (pct<.01 or pct>.99) order by yr,listing_id) to '{out}/review-pool.parquet' (format parquet)"""
)

db.sql(f"""copy (
select yr,count(*) n,countif(has_prior) repeat_ads,countif(bed_change) bed_changes,
 countif(bath_change) bath_changes,countif(area_change) area_changes,
 countif(bed_change or bath_change or area_change) any_layout_change,
 countif(peers<100) sparse,countif((bed_change or bath_change or area_change) and peers<100) sparse_layout_changes
from archive group by yr order by yr) to '{out}/layout.csv' (header,format csv)""")
db.sql(
    f"""copy (select listing_id,yr,peers,bed_change,bath_change,area_change from archive where peers<100 order by yr,listing_id) to '{out}/sparse.parquet' (format parquet)"""
)
db.sql(
    f"""copy (select listing_id,yr,open,case when pct<.01 then 'low' else 'high' end as tail,bed_change,bath_change,area_change,bedroom_text,flex,concession,stabilized,restricted from model where pct<.01 or pct>.99 order by yr,listing_id) to '{out}/model-tails.parquet' (format parquet)"""
)
print(
    db.sql(
        """select count(*),count(distinct listing_id),countif(peers<100),countif(bed_change or bath_change or area_change),countif((bed_change or bath_change or area_change) and peers<100) from archive"""
    ).fetchall()
)
print(
    db.sql(
        """select countif(pct<.01 or pct>.99),countif((pct<.01 or pct>.99) and yr<2024) from model"""
    ).fetchall()
)
