"""Compare only the two offers and the available evidence up to a listing date."""

import argparse
import duckdb
from snapshot import setup, DB, OUT


def build(c, tag):
    # Only materialize evidence for adjacent histories, never carry asks into the screen.
    c.sql(f"""create temp view pairs as select * from '{OUT}/{tag}-pairs.parquet'""")
    c.sql(f"""create temp view evidence as select listing_id,display_unit,
        property_id,rooms,hash(lower(trim(txt))) text_key,length(txt) text_len,
        list_transform(photos,x -> hash(x)) photos,list_transform(plans,x -> hash(x)) as plans
        from '{OUT}/{tag}.parquet'""")
    # Materialize one role at a time so the whole evidence cache is never in memory.
    c.sql(
        """create temp table newer as select e.* from evidence e semi join pairs p using(listing_id)"""
    )
    c.sql(
        """create temp table older as select e.* from evidence e semi join pairs p on e.listing_id=p.prior_id"""
    )
    c.sql(f"""copy (
        select p.listing_id,p.prior_id,
            a.property_id=b.property_id same_property,
            lower(a.display_unit)=lower(b.display_unit) same_display,
            a.rooms new_rooms,b.rooms old_rooms,
            a.text_len>=120 and a.text_key=b.text_key same_copy,
            len(a.photos) photo_n,len(b.photos) photo_p,
            len(list_intersect(a.photos,b.photos)) common_photos,
            len(a.plans) plan_n,len(b.plans) plan_p,
            len(list_intersect(a.plans,b.plans)) common_plans
        from pairs p join older b on p.prior_id=b.listing_id join newer a on p.listing_id=a.listing_id
        order by p.listing_id
        ) to '{OUT}/{tag}-links.parquet' (format parquet,compression zstd)""")
    c.sql(f"""create temp view links as select * from '{OUT}/{tag}-links.parquet'""")
    assert (
        c.sql("select count(*) from pairs").fetchone()
        == c.sql("select count(*) from links").fetchone()
    )
    print(
        tag,
        c.sql("""select stratum,count(*),countif(same_property),countif(same_display),countif(same_copy),
        countif(common_plans>0),countif(common_photos>=3),countif(common_plans>0 or common_photos>=3 or same_copy),
        countif(common_photos=0 and photo_n>=5 and photo_p>=5)
        from pairs join links using(listing_id,prior_id) where fold=0 group by all order by 2 desc""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["archive", "fit"])
    with duckdb.connect(config=DB) as c:
        setup(c)
        build(c, parser.parse_args().tag)
