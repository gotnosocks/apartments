"""Read only a fixed vocabulary of layout and finish details from the first captured ad."""

import argparse
import json
from pathlib import Path

import duckdb

from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify

# The rules see lower-case descriptions. Negation, shared spaces and approximate
# measurements can produce false reports. The flags are signals, not verified facts.
CUES = {
    "house": r"\b(?:single[ -]?family|(?:private|entire|whole|full) (?:home|house|townhouse|brownstone|building)|stand[ -]?alone house)",
    "floor_through": r"\b(?:floor[ -]?(?:through|thru)|full[ -]floor|entire (?:[a-z]+ )?floor|whole (?:[a-z]+ )?floor)",
    "car": r"\b(?:driveway|private (?:car|parking|garage)|dedicated parking|parking (?:spot|space)|two[ -]car)",
    "yard": r"\b(?:back[ -]?yard|private (?:rear |outdoor )?(?:garden|yard|patio)|fenced[ -]in|garden access)",
    "terrace": r"\b(?:private (?:terrace|deck|outdoor|roof)|wrap[ -]?around (?:deck|terrace)|oversized terrace)",
    "grill": r"\b(?:bbq|barbe[cq]ue|outdoor kitchen|grilling)",
    "stairs": r"\b(?:[3-9]|three|four|five|six|seven) flights?\b|\b(?:[4-9](?:th)?|fourth|fifth|sixth) floor walk",
    "entrance": r"\b(?:separate|private|own) (?:street )?(?:entrance|entry)",
    "cellar": r"\b(?:cellar|rec(?:reation)? (?:room|space)|lower (?:level|duplex)|finished basement)",
    "parlor": r"\b(?:parlo[u]?r (?:level|floor)|upper duplex|owners?['’]? duplex|maisonette)",
    "office": r"\b(?:home office|office space|den|alcove|bonus (?:room|space)|study|nursery|work from home|additional room)\b",
    "open": r"\b(?:open (?:plan|kitchen|floor plan|concept|layout)|great room)",
    "formal": r"\b(?:formal (?:living|dining)|separate dining|dining room|eat[ -]?in kitchen|entry foyer)",
    "bedroom_small": r"\b(?:twin[ -]size|full[ -]size(?:d)? bed|no living room|small (?:bedroom|second)|cozy (?:room|studio)|compact (?:studio|room))",
    "king": r"\bking[ -]?(?:size|bed|bedroom)|\bfits? (?:a )?king\b",
    "queen": r"\bqueen[ -]?(?:size|bed|bedroom)|\bfits? (?:a )?queen\b",
    "ensuite": r"\b(?:en[ -]?suite|primary suite|master suite|primary bedroom)",
    "shared": r"\b(?:shared (?:bathroom|apartment|kitchen)|private (?:bed)?room (?:in|for)|room (?:available|for rent)|room[ -]?share|coliving|co[ -]living)",
    "railroad": r"\b(?:rail[ -]?road|pass[ -]?through bedroom|tandem (?:room|bedroom))",
    "convert": r"\b(?:junior|convertible|flex|can (?:easily )?(?:convert|be converted)|already (?:flexed|converted)|pressurized wall)",
    "classic": r"\b(?:classic (?:six|seven|eight|[6-8])|pre[ -]?war (?:detail|charm|elegance))",
    "ceiling": r"\b(?:(?:double|extra|soaring|loft)[ -](?:height|high|like|ceiling)|1[1-9][ -]?(?:foot|ft|['’])|beamed ceiling)",
    "glass": r"\b(?:floor[ -]to[ -]ceiling (?:glass|windows)|walls? of (?:glass|windows)|curtain wall|wall[ -]to[ -]wall windows)",
    "corner": r"\b(?:corner (?:unit|apartment|living|residence)|dual exposure|double exposure|triple exposure|three exposures?)",
    "light": r"\b(?:sunny|bright|sunlight|natural light|sun[ -](?:drenched|filled|flooded)|southern exposure)",
    "water": r"\b(?:waterfront|hudson river|east river|river views?|water views?|harbo[u]?r views?)",
    "brick": r"\b(?:exposed brick|original detail|decorative fireplace|crown moldings?|wainscoting)",
    "closet": r"\b(?:walk[ -]?in closets?|custom closets?|dressing room|built[ -]?in closets?)",
    "appliance": r"\b(?:sub[ -]?zero|miele|viking|gaggenau|wolf (?:range|stove|oven)|bertazzoni|lacanche|thermador|fisher (?:and|&) paykel|liebherr)\b",
    "chef": r"\b(?:chef['’]?s|gourmet|custom (?:kitchen|cabinet)|integrated appliances|wine (?:fridge|cooler|refrigerator)|vented hood)",
    "island": r"\b(?:breakfast bar|kitchen island|center island|waterfall island|island kitchen)",
    "stone": r"\b(?:marble|quartz|caesarstone|carrera|carrara|calacatta|granite)",
    "spa": r"\b(?:rain(?:fall)? shower|spa[ -]like|soaking tub|steam shower|heated floors?|radiant heat|double vanity|soaker tub)",
    "steel": r"\b(?:stainless[ -]steel|ss appliances|brand[ -]new appliances)",
    "custom": r"\b(?:bespoke|white oak|herringbone|designer finishes|designer fixtures|architect[ -]designed|wide[ -]plank|custom millwork)",
    "new": r"\b(?:never (?:been )?lived in|first (?:to|one to) (?:live|occupy)|brand[ -]new (?:construction|building|development)|newly constructed|ground[ -]up)",
    "fixer": r"\b(?:as[ -]is|original condition|needs work|dated (?:kitchen|bath)|no stove|no oven|kitchenette|mini[ -]fridge)",
    "stove": r"\b(?:gas (?:range|stove|oven)|induction (?:cooktop|range)|six[ -]burner)",
    "central": r"\b(?:central (?:air|a/c|ac)|split (?:system|units?|a/c|ac)|zoned (?:heating|cooling|air))",
    "gym": r"\b(?:fitness center|residents?['’]? lounge|concierge|children['’]?s playroom|club room|co[ -]?working)",
    "private_lift": r"\b(?:key(?:ed)?[ -]?(?:elevator|lift)|private elevator|elevator opens|direct elevator)",
}

DETAILS = {
    "fireplace": ("features.list", "FIREPLACE"),
    "hardwood": ("features.list", "HARDWOOD_FLOORS"),
    "vent": ("features.list", "CENTRAL_AC"),
    "unit_wd": ("features.list", "WASHER_DRYER"),
    "balcony": ("features.privateOutdoorSpaceTypes", "BALCONY"),
    "private_roof": ("features.privateOutdoorSpaceTypes", "ROOF"),
    "patio": ("features.privateOutdoorSpaceTypes", "PATIO"),
    "garden": ("features.privateOutdoorSpaceTypes", "GARDEN"),
    "deck": ("features.privateOutdoorSpaceTypes", "DECK"),
    "view_city": ("features.views", "CITY"),
    "view_water": ("features.views", "WATER"),
    "view_skyline": ("features.views", "SKYLINE"),
    "view_park": ("features.views", "PARK"),
    "roof": ("amenities.sharedOutdoorSpaceTypes", "ROOF"),
    "parking": ("amenities.list", "PARKING"),
    "concierge": ("amenities.list", "CONCIERGE"),
    "bike": ("amenities.list", "BIKE_ROOM"),
    "super": ("amenities.list", "LIVE_IN_SUPER"),
    "package": ("amenities.list", "PACKAGE_ROOM"),
    "play": ("amenities.list", "CHILDRENS_PLAYROOM"),
}
# Only a number explicitly followed by an area unit, outside monetary expressions.
AREA = (
    r"(?:^|[\s(])([1-9][0-9]{2}|[1-9],?[0-9]{3})\s*(?:sf|sq(?:uare)?[. ]*(?:ft|feet))\b"
)


def enrich(db: duckdb.DuckDBPyConnection, dest: Path) -> None:
    """Project down to flags while scanning. Never sort or export the text."""
    paths = list(dict.fromkeys(k for k, _ in DETAILS.values()))
    selector = ",".join(
        ["'$.description'"] + [f"'$.propertyDetails.{k}'" for k in paths]
    )
    flags = [
        f"regexp_matches(txt,'{pattern.replace(chr(39), chr(39) * 2)}') as space_{name}"
        for name, pattern in CUES.items()
    ]
    flags.extend(
        f"contains(v[{2 + paths.index(key)}],'{term}') as space_{name}"
        for name, (key, term) in DETAILS.items()
    )
    db.execute(
        f"""
       copy (
        with fields as (
            select listing_id,collected_at,response_id,
             json_extract_string(raw_listing_json,[{selector}]) v
            from r where listing_type='rental'
        ), narrow as (
            select *,lower(coalesce(v[1],'')) as txt from fields
        ), flags as (
            select listing_id,collected_at,response_id,
              try_cast(replace(regexp_extract(txt,'{AREA}',1),',','') as smallint) as space_area,
              {",".join(flags)}
            from narrow
        )
        select * exclude(collected_at,response_id) from flags
        qualify row_number() over(partition by listing_id order by collected_at,response_id)=1
       ) to ? (format parquet,compression zstd)
    """,
        [str(dest)],
    )


def build(root: Path, work: Path) -> None:
    meta = manifest(root, SNAPSHOT)["records"]
    verify(root / meta["path"], meta["sha256"])
    db = duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "2100MB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp-interior"),
        }
    )
    db.read_parquet(str(root / meta["path"])).create_view("r")
    temp = work / "interior.partial"
    enrich(db, temp)
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(temp)).create_view("flags")
    audit = (
        db.sql("""select count(*) as n,count(distinct listing_id) as ids,count(space_area) as text_size,
            countif(space_area is not null and sqft is null) as extra_size,
            countif(abs(ln(sqft/space_area))<0.10 and sqft>0) as consistent_size,
            countif(space_area>0 and sqft>0) as both_size,
            sum(space_house::int) as house, sum(space_chef::int) as chef
          from flags join p using(listing_id)""")
        .df()
        .iloc[0]
        .astype(int)
        .to_dict()
    )
    if not audit["n"] == audit["ids"] == db.sql("select count(*) from p").fetchone()[0]:
        raise ValueError("Inconsistent ad details")
    temp.rename(work / "interior.parquet")
    print(audit)
    (work / "interior.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    build(args.root, args.work)
