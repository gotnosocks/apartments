"""Dry-run only, against frozen page keys. Run with PYTHONPATH=pipeline in the pipeline environment."""

from pathlib import Path

import duckdb
from models.ledger.entries import read_units

PROPOSALS = Path(__file__).with_name("2026-12-11-separations.ndjson")
ROOT = Path("pipeline/models")
DATA = Path("/data1/apartments/pipeline/datasets")


def sql(name):
    code = (ROOT / name).read_text()
    return code[code.index("\nWITH ") :]


def check(build):
    files = list(Path("pipeline/ledger/units").glob("*.ndjson"))
    assert len(read_units(files + [PROPOSALS])) == len(read_units(files)) + 3
    entries = read_units([PROPOSALS])
    ids = {lid for row in entries for lid in row["listings"]}
    assert len(ids) == 4
    with duckdb.connect() as db:
        for schema in ("ledger", "ads", "buildings"):
            db.sql(f"create schema {schema}")
        db.sql("create table buildings.details(slug varchar, building_id bigint)")
        db.sql("""create table ledger.unit_entries(entry varchar,file varchar,line integer,change varchar,
             building varchar,pages varchar[],listings varchar[],into_entry varchar,to_building varchar,
             labels varchar,retracts varchar)""")
        fields = db.table("ledger.unit_entries").columns
        db.executemany(
            "insert into ledger.unit_entries values (?,?,?,?,?,?,?,?,?,?,?)",
            [[r[k] for k in fields] for r in entries],
        )
        # No live page moves or unit ledger entries involve these three buildings.
        # Reuse the export's keys only and stub the unused non-key columns.
        db.sql(f"""create table ads.identity as
            select listing_id,page,unit_id,building,NULL::bigint as building_id,0 as records,
                   []::varchar[] as reasons from '{DATA}/rows-{build}.parquet'
            where building in (select building from ledger.unit_entries)""")
        db.sql("create table ledger.unit_status as " + sql("ledger/unit_status.sql"))
        db.sql("create table ads.placed as " + sql("ads/placed.sql"))
        assert db.sql(
            "select count(*) from ledger.unit_status where status='live'"
        ).fetchone() == (3,)
        changed = db.sql("""select p.listing_id,p.unit_id,i.unit_id from ads.placed p join ads.identity i
            using(listing_id) where p.unit_id is distinct from i.unit_id""").fetchall()
        assert {r[0] for r in changed} == ids and len(changed) == 4
        assert len({r[1] for r in changed}) == 3
        assert all(
            after.startswith(before + "~review-") for _, after, before in changed
        )
        db.sql("update ads.identity set page='incompatible' where listing_id='4570091'")
        assert db.sql(
            "select count(*) from ("
            + sql("ledger/unit_status.sql")
            + ") where status='stale'"
        ).fetchone() == (1,)
        print(build, "three live proposals, four changed ads, mismatched page blocked")


if __name__ == "__main__":
    for build in ("909cb2223723d2e6", "46c28a792e87f72e"):
        check(build)
