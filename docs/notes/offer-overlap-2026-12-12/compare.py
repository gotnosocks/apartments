"""Compare disappearance of previously verified terms within the same building."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
NOTES = HERE.parent
sys.path.insert(0, str(NOTES.parents[1] / "ops/pipeline"))
import offer_changes

PIPELINE = Path("/data1/apartments/pipeline")
FRESH = NOTES / "next-capture-2026-12-12"
ROLES = Path("output/cutoff/main/roles.parquet")
TERMINAL = ("RENTED", "DELISTED", "NO_LONGER_AVAILABLE")
MATCH = {
    "building": ("building_id",),
    "dates": ("earlier_day", "later_day"),
    "beds": ("bedrooms",),
    "offer": ("months_free", "lease_term"),
}


def read(path):
    return json.loads(path.read_text())


def match(rows, keys):
    groups = defaultdict(lambda: [[], []])
    for r in rows:
        key = tuple(r[k] for k in keys)
        if None not in key:
            groups[key][int(r["status"] == "ACTIVE")].append(int(r["lost"]))
    by_building = defaultdict(Counter)
    for (building, *_), (closed, active) in groups.items():
        if closed and active:
            by_building[building].update(
                groups=1,
                closed=len(closed),
                active=len(active),
                closed_loss=sum(closed),
                active_loss=sum(active),
                expected=len(closed) * mean(active),
            )
    if not by_building:
        return dict(buildings=0, closed=0, active=0)
    totals = Counter()
    for group in by_building.values():
        totals.update(group)

    def gap(counts):
        return (counts["closed_loss"] - counts["expected"]) / counts["closed"]

    partial = (
        [gap(totals - g) for g in by_building.values()] if len(by_building) > 1 else []
    )
    return dict(
        totals,
        buildings=len(by_building),
        with_loss=sum(g["closed_loss"] > 0 for g in by_building.values()),
        most_losses=max(g["closed_loss"] for g in by_building.values()),
        difference=gap(totals),
        equal_buildings=mean(map(gap, by_building.values())),
        drop_one_range=[min(partial), max(partial)] if partial else None,
    )


def summarize(rows):
    result = {}
    for group, statuses in [("terminal", TERMINAL), ("control", ("ACTIVE",))]:
        pool = [r for r in rows if r["status"] in statuses]
        losses = Counter(
            r["building_id"] for r in pool if r["lost"] and r["building_id"] is not None
        )
        result[group] = dict(
            n=len(pool),
            lost=sum(r["lost"] for r in pool),
            missing=sum(r["building_id"] is None for r in pool),
            buildings=len({r["building_id"] for r in pool} - {None}),
            with_loss=len(losses),
            most_losses=max(losses.values(), default=0),
        )
    keys = []
    for step, columns in MATCH.items():
        keys.extend(columns)
        result[step] = match(rows, keys)
    return result


def compare(db, new):
    changes = read(FRESH / "changes.json")
    refresh = read(FRESH / "refresh.json")
    source = changes["after" if new else "before"]["ads_file"]
    ads = PIPELINE / "datasets" / source["path"]
    db.sql("set timezone='UTC'")
    db.sql(f"attach '{PIPELINE}/state/pipeline.duckdb' as pipeline (read_only)")
    report = offer_changes.audit(db, ads)
    assert (
        report["ads_sha256"]
        == source["sha256"]
        == refresh["new" if new else "old"]["ads"]
    )
    if not new:
        assert report == read(NOTES / "exit-terms-2026-12-12/monitor.json")
    previous = offer_changes.resolve(
        PIPELINE / "datasets" / changes["before"]["ads_file"]["path"]
    )
    old_table = previous["models"]["ads.answers"]["table"]
    assert old_table == refresh["old"]["answers"]
    fresh = (
        f"anti join (select listing_id,response_id later_id from {old_table}) using(listing_id,later_id)"
        if new
        else ""
    )
    db.sql(f"""create temp table pool as
      select p.listing_id::varchar listing_id,p.status,p.lost,e.building_id,e.bedrooms,
         (a.fetched at time zone 'America/New_York')::date earlier_day,
         (e.fetched at time zone 'America/New_York')::date later_day,
         a.months_free,a.lease_term
      from pairs p {fresh}
      join exported e on e.listing_id=p.listing_id::varchar and e.response_id=p.later_id
      join ordered a on a.listing_id=p.listing_id and a.response_id=p.earlier_id
      where p.supported and p.consecutive and p.gap_days<=1 and p.in_rows
        and p.status in {TERMINAL + ("ACTIVE",)}""")
    q = db.sql("from pool order by listing_id")
    rows = [dict(zip(q.columns, r, strict=True)) for r in q.fetchall()]
    assert len({r["listing_id"] for r in rows}) == len(rows)
    for status in (*TERMINAL, "ACTIVE"):
        group = [r for r in rows if r["status"] == status]
        if new:
            expected = [
                (g["eligible"], g["lost"])
                for g in refresh["offers"]
                if g["status"] == status and g["consecutive"] and g["close_dates"]
            ]
        else:
            expected = [
                (g["stable_offers"], g["lost_offers"])
                for g in report["groups"]
                if g["status"] == status
                and g["consecutive"]
                and g["in_rows"]
                and g["elapsed_days"] == "0-1"
            ]
        assert expected == [(len(group), sum(r["lost"] for r in group))]
    result = summarize(rows)
    if not new:
        with ROLES.open("rb") as source_file:
            assert (
                hashlib.file_digest(source_file, "sha256").hexdigest()
                == read(NOTES / "recovery-cutoff-2026-12-12/counts.json")["roles"]
            )
        db.read_parquet(str(ROLES)).create_view("roles")
        q = db.sql("""select p.status='ACTIVE' as active,coalesce(role,'outside') as role,
           count(*) ads,countif(lost) lost from pool p left join roles using(listing_id)
           group by all order by 1,2""")
        result["roles"] = [dict(zip(q.columns, r, strict=True)) for r in q.fetchall()]
        assert sum(g["ads"] for g in result["roles"]) == len(rows)
    return result


if __name__ == "__main__":
    results = {}
    for new in (False, True):
        with (
            tempfile.TemporaryDirectory() as tmp,
            duckdb.connect(
                config=dict(
                    temp_directory=tmp,
                    threads=1,
                    memory_limit="900MB",
                    preserve_insertion_order=False,
                )
            ) as db,
        ):
            results["fresh" if new else "archive"] = compare(db, new)
    print(json.dumps(results, sort_keys=True, indent=2))
