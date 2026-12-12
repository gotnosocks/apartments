"""Compare source similarities and terminal asks after freezing the availability split."""

import csv
import json
from pathlib import Path
import duckdb

from census import SAFE, OUT, DB, BASE

HERE = Path(__file__).resolve().parent


def observations(c):
    reg = json.loads((BASE / "result.json").read_text())["registry"]
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp table history as select listing_id,building,unit_id,price_at::date as posted,
             bedrooms,latest_day, latest_day_how,off_day,carried_heldout as held,open
             from '{SAFE}/rows.parquet'""")
    c.sql(f"""create temp table matches as with possible as (
            select h.listing_id,t.listing_id as earlier,h.building,h.posted,t.posted as earlier_posted,
               h.bedrooms,h.bedrooms=t.bedrooms as same_beds,
               t.latest_day>=h.posted as affected,t.latest_day_how as source,t.off_day>h.posted as overlapping,
               h.posted-t.posted as gap, t.latest_day-h.posted as delay
            from history h join history t using(building,unit_id)
            where h.held and not t.held and not h.open
            qualify row_number() over (partition by h.listing_id order by affected desc,t.posted desc,t.listing_id desc)=1)
           select p.*,left(r.bbl::varchar,1) as borough,
             case when year(posted)<2020 then 0 when year(posted)<2023 then 1 else 2 end era,
             case when gap<=14 then 1 when gap<=30 then 2 when gap<=60 then 3 when gap<=90 then 4 else 5 end as distance
           from possible p join '{reg}' r using(building)
           where affected or gap<=90""")
    assert c.sql(
        "select countif(affected),countif(not affected),count(distinct listing_id) from matches"
    ).fetchone() == (1500, 18482, 19982)
    c.sql(f"""create temp table evidence as
            select listing_id,property_id,lower(display_unit) as label,md5(lower(trim(txt))) as hash,
              length(txt) as length,photos,plans from 'output/identity/fit.parquet'
            where listing_id in (select listing_id from matches union all select earlier from matches)""")
    c.sql(f"""create temp table asks as select listing_id,latest_ask from '{SAFE}/rows.parquet'
                 semi join evidence using(listing_id)""")
    c.sql("""create temp table pairs as with markers as (
             select m.*,
                a.property_id=b.property_id as same_property,a.label=b.label as same_display,
                a.hash=b.hash and a.length>=120 as same_copy,
                len(list_intersect(a.photos,b.photos))>=5 as five_photos,
                len(list_intersect(a.plans,b.plans))>0 as shared_plan,
                x.latest_ask=y.latest_ask as equal_ask
             from matches m join evidence a using(listing_id) join evidence b on b.listing_id=m.earlier
             join asks x on x.listing_id=m.listing_id join asks y on y.listing_id=m.earlier)
          select *,countif(affected) over w as exposed,countif(not affected) over w as controls
          from markers window w as (partition by borough,era,bedrooms,distance)""")
    assert c.sql("select count(*) from pairs").fetchone() == (19982,)


def report(c):
    # A missing media key is absence of evidence. Never count two missing keys as a match.
    metrics = (
        "same_property",
        "same_display",
        "same_copy",
        "five_photos",
        "shared_plan",
        "same_beds",
        "overlapping",
        "equal_ask",
    )
    pct = ",".join(f"sum(if({k},weight,0))/sum(weight) as {k}" for k in metrics)
    out = []
    for name, condition, weight in [
        ("late", "affected", "1"),
        ("matched_late", "affected and controls>0", "1"),
        ("matched_prior", "not affected and exposed>0", "exposed/controls"),
        ("other_within_90", "not affected", "1"),
    ]:
        row = (
            c.sql(f"""select count(*) n, count(distinct building) buildings,round(sum(weight),4) mass,{pct}
        from (select *,{weight} as weight from pairs where {condition})""")
            .to_arrow_table()
            .to_pylist()[0]
        )
        out.append(dict(group=name, **row))
    assert out[1]["mass"] == out[2]["mass"]
    with (HERE / "mechanism.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print([(x["group"], x["n"], round(x["equal_ask"], 4)) for x in out])
    print(
        c.sql(
            "select source,count(*),median(delay),median(gap) from pairs where affected group by all"
        ).fetchall()
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        observations(c)
        report(c)
