"""Narrow text placement. Exclude every structured private outdoor signal."""

from inventory import CACHE, CODES, DATA, DB, FILES, HERE, OUT, TYPES
import csv
import duckdb

ITEM = r"(?:balcony|terrace|patio|back[- ]?yard|yard)"
OWN = rf"(?:your (?:very )?own )?private (?:(?:landscaped|spacious|large|oversized|wrap[- ]?around|fenced[- ]in|outdoor|enclosed|south[- ]facing|expansive|planted|sunny|massive|huge|quiet|secluded) )?{ITEM}\b"
UNIT = r"(?:apt|apartment|duplex|home|unit|condo|loft|residence|studio|bedroom|bed|br|bath|ba|kitchen|living room|dining room|suite|living area)"
LINK = r"(?:with|has|featur(?:es|ing)|includes|boasts|comes with|opens (?:out )?(?:to|onto)|leads (?:out )?(?:to|onto)|walk out (?:to|onto)|offers|and|plus|w/|\+)"
AT = rf"\b{UNIT} (?:{LINK} )?(?:(?:a|an|its|your|direct access to (?:a|the|your)|access to (?:a|the|your)) )?{OWN}|\b{OWN} (?:off|from|accessed from|connected to|outside) (?:the |your )?{UNIT}\b"
LEAD = rf"^[^a-z0-9]{{0,8}}{OWN}"
BLOCK = rf"\b(?:option(?:al)?|add[- ]on|additional (?:fee|cost|rent)|extra (?:fee|cost|rent)|fee applies|building private|private building|permitted use|photos? (?:are |of )(?:a |another |similar )?different|available (?:in|on) (?:some|certain)|not included|may (?:have|include)|subject to availability|units? available|units? starting|select residences)\b|{OWN} (?:views?|access only|available separately|in (?:some|select)|rights)\b"


def build(c, tag):
    q = f"""with t as (select s.*,lower(regexp_replace(txt,'[[:space:]]+',' ','g')) d,
           coalesce(len(json_extract_string(features,'$.privateOutdoorSpaceTypes[*]')),0)>0 secondary
           from '{OUT}/{tag}.parquet' s join '{CACHE}/{tag}.parquet' x using(listing_id)
           where not s.stated and s.direct),
           marked as (select * exclude(d),regexp_matches(d,'{AT}') placed,
               regexp_matches(d,'{LEAD}') as headline, regexp_matches(d,'{BLOCK}') blocked,
               regexp_extract(d,'{OWN}',0) phrase from t)
           select m.*,a.records=1 as single_capture,
               case when not secondary and not veto and not blocked and records=1
                     then case when placed then 'linked' when headline then 'heading' end end route
            from marked m join '{DATA}/ads-{FILES[tag][1]}.parquet' a using(listing_id)"""
    c.sql(
        f"copy ({q} order by listing_id) to '{OUT}/{tag}-claims.parquet' (format parquet)"
    )
    t = f"'{OUT}/{tag}-claims.parquet'"
    if tag == "fit":
        fields = ["feat:PRIVATE_OUTDOOR_SPACE"] + [
            "private_outdoor:" + k for k in TYPES
        ]
        flag = " or ".join('coalesce("' + field + '",false)' for field in fields)
        print(
            "code overlap",
            c.sql(
                f"select count(*),countif({flag}),countif(x.listing_id is null) from {t} left join '{CODES}' x using(listing_id) where route is not null"
            ).fetchone(),
        )
    r = c.sql(f"""select fold,route,count(*) n,count(distinct building) buildings
       from {t} group by 1,2 order by 1,2""")
    print(tag, r.fetchall(), flush=True)
    with (HERE / f"claims-{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(r.columns)
        w.writerows(r.fetchall())


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        for tag in FILES:
            build(c, tag)
