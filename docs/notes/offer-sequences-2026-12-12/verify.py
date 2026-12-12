"""Replay every eligible one-day transition in Python, independently of the monitor."""

from collections import Counter, defaultdict, namedtuple
from datetime import UTC
import hashlib
from itertools import groupby, pairwise
import json
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import duckdb

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "next-capture-2026-12-12"
PIPELINE = Path("/data1/apartments/pipeline")
NY = ZoneInfo("America/New_York")
Pair = namedtuple("Pair", "ad first last closed lost latest eligible key")


def pairs(db, side, expected):
    refresh = json.loads((INPUT / "refresh.json").read_text())[side]
    table = refresh["answers"]
    assert expected["table"] == table
    assert db.sql(f"select count(*) from {table}").fetchone()[0] == refresh["n"]
    ads = PIPELINE / "datasets" / f"ads-{refresh['ads'][:16]}.parquet"
    with ads.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == expected["ads_sha256"]
            == refresh["ads"]
        )
    db.read_parquet(str(ads)).create_view("exported", replace=True)
    # Read every successful record for listings with repeat answers.
    query = db.sql(f"""with repeated as (
        select listing_id from {table} where outcome='record'
        group by listing_id having count(*)>1)
        select r.listing_id ad,r.response_id rid,r.fetched at time zone 'UTC' instant,r.status state,
          r.page_price price,r.months_free free,r.lease_term term,r.net_effective_rent net,
          r.building_id bld,r.unit_slug slug,e.in_rows ok,e.response_id final_id
        from {table} r join repeated t on t.listing_id=r.listing_id
        left join exported e on e.listing_id=r.listing_id::varchar
        where r.outcome='record' order by r.listing_id,r.fetched""")
    Row = namedtuple("Row", query.columns)

    def stream():
        while batch := query.fetchmany(2048):
            yield from map(Row._make, batch)

    for ad, records in groupby(stream(), key=lambda r: r.ad):
        history = list(records)
        assert history[-1].final_id == history[-1].rid
        assert len(history) == len({r.instant for r in history})
        for a, b in pairwise(history):
            if a.state != "ACTIVE" or b.state not in {
                "ACTIVE",
                "RENTED",
                "NO_LONGER_AVAILABLE",
                "DELISTED",
            }:
                continue
            dates = (
                a.instant.replace(tzinfo=UTC).astimezone(NY).date(),
                b.instant.replace(tzinfo=UTC).astimezone(NY).date(),
            )
            if (
                (dates[1] - dates[0]).days > 1
                or not a.price
                or a.price <= 0
                or a.price != b.price
            ):
                continue
            if not a.term or not a.free or not 0 < a.free < a.term or a.net is None:
                continue
            if abs(a.net - a.price * (a.term - a.free) / a.term) > 1:
                continue
            if not (
                a.slug
                and a.bld
                and a.slug.strip()
                and a.bld.strip()
                and (a.slug, a.bld) == (b.slug, b.bld)
            ):
                continue
            assert b.ok is not None
            yield Pair(
                ad,
                a.rid,
                b.rid,
                b.state != "ACTIVE",
                b.free is b.term is b.net is None,
                b.rid == b.final_id,
                b.ok,
                (a.bld, dates, a.free, a.term),
            )


def check(rows, totals):
    peers = defaultdict(list)
    for p in rows:
        peers[p.key, p.closed].append(p)
    matched = set()
    latest = set()
    for p in rows:
        for q in peers[p.key, not p.closed]:
            if p.ad != q.ad:
                matched.add(p)
                if p.latest and q.latest:
                    latest.add(p)
    for closed, name in [(True, "terminal"), (False, "active")]:
        cohort = {p for p in rows if p.closed == closed}
        m = matched & cohort
        last = latest & cohort
        expected = totals[name]
        counts = dict(
            transitions=len(cohort),
            ads=len({p.ad for p in cohort}),
            losses=sum(p.lost for p in cohort),
            matched_pairs=len(m),
            matched_ads=len({p.ad for p in m}),
            matched_losses=sum(p.lost for p in m),
            buildings=len({p.key[0] for p in m}),
            latest_pairs=sum(p.latest for p in cohort),
            matched_latest=len(last),
            matched_latest_losses=sum(p.lost for p in last),
        )
        assert counts == {k: expected[k] for k in counts}
        assert (
            len(cohort)
            == expected["pairs"]
            - expected["identity_unconfirmed"]
            - expected["tied_times"]
        )
    return matched


def summarize(rows):
    matched = [p for p in rows if p.closed]
    losses = Counter(p.key[0] for p in matched if p.lost)
    return dict(
        terminal=len(matched),
        losses=losses.total(),
        buildings_with_loss=len(losses),
        maximum_building_loss=max(losses.values(), default=0),
        active=sum(not p.closed for p in rows),
        active_losses=sum(p.lost and not p.closed for p in rows),
    )


def run(db):
    db.sql(f"attach '{PIPELINE}/state/pipeline.duckdb' as pipeline (read_only)")
    db.sql("set timezone='UTC'")
    summary = {}
    previous = set()
    for side, day in [("old", "dec11"), ("new", "dec12")]:
        expected = json.loads((HERE / (day + ".json")).read_text())
        rows = list(pairs(db, side, expected))
        assert len(rows) == len(set(rows))
        matches = check(rows, expected["all_records"])
        check([p for p in rows if p.eligible], expected["eligible"])
        keys = {p._replace(eligible=None, latest=None) for p in matches}
        summary[day] = summarize(keys)
        if previous:
            assert previous <= keys
            summary["additional_matches"] = summarize(keys - previous)
        previous = keys
    return summary


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(threads=1, temp_directory=tmp, memory_limit="900MB")
        ) as db,
    ):
        print(json.dumps(run(db), sort_keys=True, indent=2))
