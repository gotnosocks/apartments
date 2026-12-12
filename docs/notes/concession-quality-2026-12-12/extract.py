"""Rent-free audit of the previously implemented free-month parser. Keep outcomes separate."""

import argparse
from pathlib import Path

import duckdb

from rentfrontier import b0freetext as parser

ROOT = Path("/data1/apartments")
DATA = ROOT / "pipeline/datasets"
OUT = Path("output/terms")
DB = dict(threads=3, memory_limit="2000MB", preserve_insertion_order=False)
BUILDS = {"archive": "909cb2223723d2e6", "fit": "46c28a792e87f72e"}
BASE = (
    ROOT
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)

# Over-select possible offers. The named parser makes the actual reading.
FILTER = r"free|concession|complimentary|on\s+us\b|waived|abatement|net[\s-]*effective|\bnet\s|price\s+of"


def read(text):
    offers = parser.statements(text)
    months, term, kind, n = parser.parse(text, offers)
    return dict(
        months=months,
        term=term,
        kind=kind,
        n=n,
        offers=len(offers),
        basis=parser.basis_stated(text, offers),
        linked=any(o.basis for o in offers),
    )


def run(c, tag):
    c.sql("set timezone='UTC'")
    c.create_function(
        "read_terms",
        read,
        ["VARCHAR"],
        dict(
            months="DOUBLE",
            term="DOUBLE",
            kind="VARCHAR",
            n="INTEGER",
            offers="INTEGER",
            basis="VARCHAR",
            linked="BOOLEAN",
        ),
        null_handling="special",
    )
    c.sql(f"""create temporary table texts as select listing_id,txt from 'output/identity/{tag}.parquet'
    where regexp_matches(txt,'{FILTER}','i') and regexp_matches(txt,'month|week|free|concession|\\bmos?\\b|waived|abatement|complimentary|price\\s+of|on\\s+us','i')""")
    print(
        tag,
        c.sql("select count(*),count(distinct txt) from texts").fetchone(),
        flush=True,
    )
    # Reuse only exact duplicate strings within this snapshot.
    c.sql(
        "create temporary table readings as select txt,read_terms(txt) as t from (select distinct txt from texts)"
    )
    path = OUT / f"{tag}-parse.parquet"
    c.sql(f"""copy (select r.listing_id,r.building,md5_number_lower(r.building)%2 as fold,
           year(r.price_at) as yr,r.months_free,r.lease_term,t.*
           from '{DATA}/rows-{BUILDS[tag]}.parquet' r join texts e using(listing_id)
           join readings using(txt) where t.months>0 order by r.listing_id)
           to '{path}' (format parquet,compression zstd)""")
    print(
        tag,
        c.sql(f"""select basis,kind, count(*) as n,count(months_free) as coded,
           countif(months_free is null and term between 12 and 24 and offers=1) as missing,
           countif(months_free=months) as same
           from '{path}' where fold=0 group by all order by 3 desc limit 10""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=BUILDS)
    with duckdb.connect(config=DB) as db:
        run(db, p.parse_args().tag)
