"""The forecast cohort and history are fixed before joining the first new label."""

import json

import duckdb
import pytest

from rent_scm.arrival import DAY, HERE, identities, next_export, score, validate_plan
from rent_scm.evaluate import load


def test_select_first_complete_export_in_window(tmp_path):
    catalog = tmp_path / "catalog.ndjson"
    first = "2026-12-13T09:00:00Z"

    def entry(ts):
        return dict(built=ts, rows="a", records="b", buildings="c", ads_file="d")

    rows = [
        entry("2026-12-13T18:00:00+00:00"),
        entry("2026-12-13T08:59:59Z"),
        entry("2026-12-14T00:00:00Z"),
        dict(entry(first), records=None),
        entry(first),
    ]
    catalog.write_text("\n".join(map(json.dumps, rows)))
    assert next_export(tmp_path, DAY) == entry(first)
    catalog.write_text("\n".join(map(json.dumps, rows[1:4])))
    assert next_export(tmp_path, DAY) is None


def test_match_previous_ids_only_through_split_key():
    with duckdb.connect(config={"threads": 1}) as db:
        db.sql("create table prior(listing_id bigint,uid int)")
        db.sql("insert into prior values (1,100),(2,100),(3,231)")
        db.sql("create table old_rows(listing_id varchar, split_unit varchar)")
        db.sql("insert into old_rows values ('1','a'),('2','a'),('3','b')")
        db.sql("create table new_rows(listing_id varchar, split_unit varchar)")
        db.sql("insert into new_rows values ('8','z'),('6','c'),('5','a'),('7','c')")
        seen = identities(db)
        assert seen.listing_id.tolist() == [5, 6, 7, 8]
        assert seen.prior_keys.tolist() == [1, 0, 0, 0]
        assert seen.uid.iloc[0] == 100 and seen.uid.iloc[1:].min() > 231
        assert seen.uid.iloc[1] == seen.uid.iloc[2] != seen.uid.iloc[3]
        db.sql("update old_rows set split_unit='a' where listing_id='3'")
        with pytest.raises(ValueError, match="Ambiguous"):
            identities(db)


def test_history_contract_precedes_prediction_and_seal_precedes_label(tmp_path):
    plan = load(HERE / "arrival_plan.json")
    entry = dict(
        day=DAY,
        built="2026-12-13T10:54:30Z",
        previous={"sha256": plan["snapshot"]},
        history_sha256=plan["history_sha256"],
    )
    validate_plan(entry)
    with pytest.raises(ValueError, match="cohort"):
        validate_plan(dict(entry, history_sha256={}))
    with pytest.raises(FileNotFoundError, match="seal.json"):
        score(tmp_path, tmp_path)
