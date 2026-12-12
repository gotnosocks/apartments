"""Search opening descriptions for offers described by permitted uses or shop fittings."""

import csv
from pathlib import Path
import duckdb

HERE = Path(__file__).resolve().parent
OUT = Path("output/uses")
DB = dict(memory_limit="950MB", threads=2, preserve_insertion_order=False)
# Search the first 500 normalized characters so neighborhood amenity lists
# well into a residential description don't dominate the review.
PATTERNS = {
    "uses": r"\b(?:ideal|suited|suitable|perfect|great|excellent|zoned|use[ds]?|built|ready|approved|designed|set[ -]up|configured|space|available|opportunity)\b.{0,52}\b(?:retail|medical|dental|salon|restaurant|pharmacy|day ?care|clinic|showroom|professional office|commercial use|office use)\b",
    "store": r"\b(?:retail|commercial|storefront|store front|medical|dental|professional|warehouse|industrial|office) (?:spaces?|stores?|premises|frontage|uses?|rentals?|rent|leases?|lofts?|units?)\b",
    "fitout": r"\b(?:buil[td][ -]to[ -]suit|built out (?:as|for)|vented for|roll[ -]?down gates?|roll[ -]?up doors?|[0-9]+ (?:linear )?(?:ft|feet) (?:of )?(?:glass |street |store )?frontage|taxes and cam|turn[ -]?key restaurant|white box(?:ed)? (?:condition|space)|all uses considered|no food (?:use|business)|restaurant equipment|loading docks?|dry uses? only)\b",
}


def search(c, tag):
    tests = ", ".join(
        f"regexp_matches(t,'{pat}') as {key}" for key, pat in PATTERNS.items()
    )
    c.sql(f"""copy (with normalized as (
        select listing_id,substr(lower(regexp_replace(txt,'[[:space:]]+',' ','g')),1,500) t
        from 'output/identity/{tag}.parquet' where txt is not null),
    scanned as (select listing_id,{tests} from normalized)
    select * from scanned where uses or store or fitout order by listing_id)
    to '{OUT}/{tag}.parquet' (format parquet)""")
    result = c.sql(f"""select uses,store,fitout,count(*) n,countif(p.listing_id is null) missed
         from '{OUT}/{tag}.parquet' a left join 'output/product/{tag}.parquet' p using(listing_id)
         group by all order by 1,2,3""").fetchall()
    print(tag, result, flush=True)
    with (HERE / f"hits-{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["uses", "store", "fitout", "n", "outside_previous_screen"])
        w.writerows(result)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        for tag in ["archive", "fit"]:
            search(c, tag)
