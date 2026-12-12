"""Inventory current evidence for private laundry where the fitted input is silent."""

import csv
from pathlib import Path
import duckdb
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from snapshot import DATA, FILES, OUT as CACHE

OUT = Path("output/laundry")
DB = dict(memory_limit="1100MB", threads=2, preserve_insertion_order=False)

PAIR = r"(?:w\s*[/&]\s*d|washer\s*(?:and|&|/|\+|-)\s*dryer)"
LOC = (
    r"(?:in[- ](?:unit|apartment|apt|home|suite|residence)|private|your (?:very )?own)"
)
DIRECT = rf"\b(?:{LOC} (?:[a-z-]+ ){{0,3}}(?:{PAIR}|laundry)|(?:{PAIR}|laundry) (?:is |located |right )?in[- ](?:the |this |your |each )?(?:unit|apartment|apt|home|suite|residence))\b"
DWELLING = r"(?:unit|apartment|apt|home|suite|residence)"
MODIFIER = r"(?:full[- ]size[d]?|stacked|stackable|bosch|premium|brand new|new|personal|vented)"
PLACED = rf"\b(?:in[- ]{DWELLING} (?:{MODIFIER} ){{0,2}}(?:{PAIR}|laundry)|(?:{PAIR}|laundry) (?:is |located |right )?in[- ](?:the |this |your |each )?{DWELLING})\b"
VETO = r"\b(?:shared|communal|laundromat|common laundry|each floor|every floor|down the hall|basement laundry|select(?:ed)? (?:unit|residence|apartment|home)s?|hook[ -]?ups?|connections?|optional|[a-z-]*install[a-z]*|coming soon|extra (?:fee|cost|charge)|for a fee|additional (?:fee|cost|charge)|rent[a-z]* separately|can be added|available in some)\b"
DENY = rf"\b(?:not|no|without|except|exclud[a-z]*|lack[a-z]*|doesn.t|isn.t|won.t)\b[^.!?;]{{0,55}}\b(?:{PAIR}|laundry|washer|dryer)\b|\b(?:{PAIR}|laundry) (?:is |are )?(?:not|unavailable|excluded)\b"


def scan(c, tag):
    rows, ads, _ = FILES[tag]
    c.sql(f"""copy (with candidates as (
        select listing_id,lower(regexp_replace(txt,'[[:space:]]+',' ','g')) as d
        from '{CACHE}/{tag}.parquet' where regexp_matches(lower(txt),'laundry|washer|w[ /&]+d\\b')),
       marked as (select listing_id,regexp_matches(d,'{DIRECT}') as direct,
               regexp_matches(d,'{PLACED}') as placed,
               regexp_matches(d,'\\b{PAIR}\\b') as pair,
               regexp_matches(d,'{VETO}') or regexp_matches(d,'{DENY}') as veto
               from candidates)
       select m.*,r.laundry_type,r.building,md5_number_lower(r.building)%2 as fold,year(r.price_at) as yr,
                list_contains(a.conflicts,'laundry_type') as conflicting
          from marked m join '{DATA}/rows-{rows}.parquet' r using(listing_id)
          join '{DATA}/ads-{ads}.parquet' a using(listing_id)
          where m.pair or m.direct or m.placed order by m.listing_id)
          to '{OUT}/{tag}.parquet' (format parquet,compression zstd)""")
    result = c.sql(f"""select laundry_type,count(*),countif(direct),countif(direct and not veto),
                   countif(direct and not veto and not conflicting), countif(placed and not veto and not conflicting), countif(pair and not direct and not veto and not conflicting)
            from '{OUT}/{tag}.parquet' group by 1 order by 1""").fetchall()
    print(tag, result, flush=True)
    with (HERE / f"{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "coded",
                "mentions",
                "direct",
                "after_veto",
                "uncontested",
                "placed",
                "unlocated_pair",
            ]
        )
        w.writerows(result)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"set temp_directory='{OUT}/spill'")
        for tag in ("archive", "fit"):
            scan(db, tag)
