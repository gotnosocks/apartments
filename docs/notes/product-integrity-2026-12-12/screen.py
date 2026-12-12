"""A review queue for listings offering something other than a whole home."""

import argparse
from pathlib import Path
import duckdb

OUT = Path("output/product")
DATA = Path("/data1/apartments/pipeline/datasets")
ROWS = dict(archive="909cb2223723d2e6", fit="46c28a792e87f72e")
DB = dict(memory_limit="1600MB", threads=2, preserve_insertion_order=False)

# The Nov 14 label check, with parking and storage added. Labels never justify an exclusion alone.
LABEL = r"store|retail|comm|salon|restaurant|medical|dental|profspace|professional|^#?prof$|showroom|warehouse|office|garage|parking|storage|^#?(?:pkg|prkg|park)\d*$"
NEG_LABEL = r"home ?office|w/office|with-\d*-?office|residential|apartment|commons"
SIGNALS = {
    "business": r"\b(?:commercial|retail|showroom|storefront|office|medical|restaurant|warehouse|industrial|professional|business) (?:space|suite|store|unit|condo|office|premises)?s? ?(?:for (?:rent|lease|leasing|sublease)|available (?:now|for (?:rent|lease|occupancy)))\b|\b(?:rent|lease) (?:this |a |our )?(?:office space|storefront|retail space|commercial space)\b|\b(?:commercial|office|professional|retail|business) use only\b|\bnot (?:a |for )?residential\b",
    "practice": r"\b(?:medical|dental|doctor'?s?|law|attorney'?s?) (?:practice|office|suite|space|clinic)s?\b|\b(?:treatment|exam|examination|consultation) rooms?\b|\b(?:professional|medical) suite\b",
    "workplace": r"\b(?:person office|desks? (?:with|w/)rolling|signage rights|key money|grease trap|vanilla box|triple net lease|high foot traffic|tax escalations?|retail frontage|food use (?:ok|allowed|permitted)|cam charges|commercial lease|office lease)\b",
    "parking": r"\b(?:parking (?:space|spot)|garage (?:space|spot)|storage (?:unit|room|space|locker))s? (?:for (?:rent|lease)|only)\b|\b(?:renting out|renting my|lease my) (?:a |my )?(?:parking space|space in the garage|parking spot)\b",
    "room": r"\b(?:room[- ]?mate[s]? (?:wanted|needed|sought)|seeking (?:a |one |female |male )*room[- ]?mate|looking for (?:a |one |another |female |male )*room[- ]?mate (?:to |for )|(?:one|1|private|single|individual|furnished) (?:bed)?room (?:for rent|available) (?:in|within) (?:a |an |the |this )?\d|(?:renting|offering) (?:only |just )?(?:a |one |1 |the )?(?:bed)?room in (?:a|an|this) |this is (?:only |just )?a (?:room|bedroom) (?:rental|for rent)|(?:individual|separate|by the) (?:bed)?room leases?)\b",
}


def create(c, tag):
    OUT.mkdir(parents=True, exist_ok=True)
    c.sql("set timezone='UTC'")
    fields = ", ".join(
        "regexp_matches(txt,'" + pat.replace("'", "''") + "') as " + key
        for key, pat in SIGNALS.items()
    )
    c.sql(f"""copy (with src as (
      select listing_id,lower(coalesce(display_unit,'')) as unit_name,
        regexp_replace(lower(coalesce(txt,'')),'[[:space:]]+',' ','g') txt
      from 'output/identity/{tag}.parquet'),
    signals as (select listing_id,regexp_matches(unit_name,'{LABEL}') and not regexp_matches(unit_name,'{NEG_LABEL}') as unit_label,
        {fields} from src)
    select s.*,md5_number_lower(r.building)%2 as fold,year(r.price_at) as yr
    from signals s join '{DATA}/rows-{ROWS[tag]}.parquet' r using(listing_id)
    where unit_label or {" or ".join(SIGNALS)}
    order by listing_id) to '{OUT}/{tag}.parquet' (format parquet, compression zstd)""")
    print(
        tag,
        c.sql(f"""select fold,count(*),countif(unit_label),countif(business),countif(practice),countif(workplace),
            countif(parking),countif(room) from '{OUT}/{tag}.parquet' group by fold order by fold""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=ROWS)
    with duckdb.connect(config=DB) as c:
        create(c, p.parse_args().tag)
