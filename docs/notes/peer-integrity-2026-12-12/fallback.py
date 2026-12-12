"""Leave a building out of its reference pool and measure agreement on the training set."""

import csv
from pathlib import Path
import duckdb

from replay import DB, OUT, inputs


def groups(c, split, perturb=False):
    # Testing perturbations on the source table, before any pool filters.
    first = f"if({split},first_ask*50,first_ask)" if perturb else "first_ask"
    c.sql(f"""create or replace temp table members as
        select listing_id, building, neighbourhood, bedrooms, year(price_at) as yr, {first} as first_ask
        from kept where included and not {split}""")
    c.sql("""create or replace temp table nearby as
      with queries as (
        select k.listing_id,k.building,k.bedrooms,k.neighbourhood,k.price_at,k.first_ask,year(k.price_at) yr
        from kept k semi join hits using(listing_id)),
      bld as (
        select t.listing_id,median(ln(p.first_ask)) as building_peer,count(p.first_ask) as same_n
        from queries t left join members p on p.building=t.building and p.bedrooms=t.bedrooms
                 and t.listing_id<>p.listing_id group by t.listing_id),
      hood as (
        select t.listing_id,median(ln(p.first_ask)) as area_peer,count(p.first_ask) as area_n
        from queries t left join members p on p.neighbourhood=t.neighbourhood and p.bedrooms=t.bedrooms
            and p.yr=t.yr and t.building<>p.building group by t.listing_id)
      select t.*,b.building_peer,b.same_n,h.area_n,if(h.area_n>=20,h.area_peer,null) area_peer
      from queries t join bld b using(listing_id) join hood h using(listing_id)""")


def choose(c, name, expr):
    sql = Path("pipeline/models/analysis/latest_ask.sql").read_text()
    suffix = sql[sql.index("s1 AS (") :]
    c.sql(f"""create or replace temp table {name} as with peer as (
         select listing_id,price_at,first_ask as first,{expr} as peer from nearby), {suffix}""")


def study(c):
    inputs(c)
    c.sql(f"""create temp table discovered as
        select distinct listing_id::varchar listing_id from read_csv('{OUT}/*-exclude_test.csv')""")
    assert c.sql("select count(*) from discovered").fetchone() == (14,)
    out = []
    for split in ("original", "replication"):
        groups(c, split)
        choose(c, "none_available", "null::double")
        choose(c, "local_only", "building_peer")
        choose(c, "area_only", "area_peer")
        choose(c, "proposal", "coalesce(building_peer,area_peer)")
        c.sql(f"""create or replace temp table scores as
            select n.listing_id,n.building,n.same_n,n.area_n,n.bedrooms,n.yr,
               count_check.listing_id is not null as discovered,
               k.{split} as held,k.open, k.first_ask,k.latest_ask as prior,
               p.latest_ask corrected,p.how,
               p.latest_ask<>k.latest_ask as changed,
               (k.latest_ask_how<>p.how) as different_path,
               b.latest_ask as ref, w.latest_ask as no_peer,a.latest_ask as area,
               h.digit_page, h.live,
               greatest(coalesce(h.live,k.first_ask)/k.first_ask,k.first_ask/coalesce(h.live,k.first_ask)) as ratio,
               a.latest_ask<>w.latest_ask or b.latest_ask<>w.latest_ask as discriminates
            from nearby n join hits h using(listing_id)
            join proposal p using(listing_id) join local_only b using(listing_id)
            join none_available w using(listing_id) join area_only a using(listing_id)
            join kept k using(listing_id) left join discovered count_check using(listing_id)""")
        print(
            split,
            c.sql("""select held, countif(same_n=0),countif(changed),
                    countif(changed and discovered),countif(different_path)
                    from scores group by all order by held""").fetchall(),
            flush=True,
        )
        c.sql(f"""copy (select * from scores where changed or different_path or discovered order by listing_id)
            to '{OUT}/{split}-choices.parquet' (format parquet)""")
        rows = c.sql("""select case when (ratio between 9 and 11)
                    or greatest(digit_page/first_ask,first_ask/digit_page) between 9 and 11
                    then 'digit' else 'other' end as category, count(*) as n,
                 countif(area_n>=20) as enough,
                 countif(ref=no_peer) as no_peer_matches, countif(ref=area) as area_matches,
                 countif(discriminates) as disputed, countif(discriminates and ref=no_peer) as no_peer_disputed,
                 countif(discriminates and ref=area) as area_disputed
              from scores where same_n>=5 and not held and not discovered
              group by all order by 1""")
        keys = rows.columns
        out.extend(
            dict(split=split, **dict(zip(keys, r, strict=True)))
            for r in rows.fetchall()
        )
        groups(c, split, perturb=True)
        choose(c, "test", "coalesce(building_peer,area_peer)")
        assert (
            c.sql("""select count(*) from test t full join proposal p using(listing_id)
                 where t.latest_ask is distinct from p.latest_ask or t.how is distinct from p.how""").fetchone()
            == (0,)
        )
    with (OUT / "fallback.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        study(db)
