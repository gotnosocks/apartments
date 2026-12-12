"""Adversarial source histories. No price columns are needed for the review queue."""

import json
from datetime import date, timedelta

import duckdb
import pyarrow as pa
import pytest

from rentfrontier.history_screen import find


def example(change_floor):
    rows, ads, records = [], [], []
    for i in (1, 2):
        day = date(2023, i, 1)
        lid = str(i)
        label = f"{i}a" if change_floor else "1a"
        rows.append(
            dict(
                listing_id=lid,
                building="house",
                label_unit="base",
                unit_id=label,
                split_unit="base" if change_floor else lid,
                price_at=day,
                page=f"house/{label}",
                bedrooms=1 if change_floor else i,
                listed_floor=int(label[0]),
                full_baths=1,
                half_baths=0,
                square_feet=750,
            )
        )
        ads.append(
            dict(
                listing_id=lid,
                in_rows=True,
                on_day=day,
                off_day=day + timedelta(days=10),
            )
        )
        raw = dict(
            description=f"Unit {i}",
            propertyId="p",
            propertyDetails=dict(address=dict(displayUnit=label.upper()), roomCount=3),
            media=dict(
                photos=[dict(key=f"{label}-{j}") for j in range(5)], floorPlans=[]
            ),
        )
        records.append(
            dict(
                listing_id=i,
                response_id=f"capture{i}",
                collected_at=day,
                last_collected_at=day + timedelta(days=2),
                raw_listing_json=json.dumps(raw),
            )
        )
    return rows, ads, records


def run(rows, ads, records):
    with duckdb.connect() as db:
        for k, v in (("source_rows", rows), ("ads", ads), ("records", records)):
            db.register(k, pa.Table.from_pylist(v))
        return find(db).to_pylist()


@pytest.mark.parametrize("floor,review", [(True, "separate"), (False, "reconnect")])
def test_distinct_pages_or_strong_shared_media(floor, review):
    rows, ads, records = example(floor)
    old = dict(
        records[0],
        response_id="obsolete",
        collected_at=date(2023, 1, 2),
        last_collected_at=date(2023, 1, 2),
        raw_listing_json="{}",
    )
    (pair,) = run(rows[::-1], ads, [old, *records])
    assert (pair["review"], pair["prior_id"], pair["listing_id"]) == (review, "1", "2")
    assert pair["prior_response_id"] == "capture1"
    assert pair["common_photos"] == (0 if floor else 5)
    assert not {"txt", "description", "raw_listing_json", "display_unit"} & pair.keys()


@pytest.mark.parametrize(
    "error",
    ["unconfirmed", "same_copy", "shared_key", "bad_floor", "other_building", "tied"],
)
def test_separation_abstains(error):
    rows, ads, records = example(True)
    if error == "unconfirmed":
        records[0]["raw_listing_json"] = "{}"
    if error == "same_copy":
        for r in records:
            obj = json.loads(r["raw_listing_json"])
            obj["description"] = "template " * 25
            r["raw_listing_json"] = json.dumps(obj)
    if error == "shared_key":
        for r in records:
            obj = json.loads(r["raw_listing_json"])
            obj["media"]["floorPlans"] = [dict(key="rare")]
            r["raw_listing_json"] = json.dumps(obj)
    if error == "bad_floor":
        rows[1]["listed_floor"] = 3
    if error == "other_building":
        rows[1]["building"] = "other"
    if error == "tied":
        rows.append(dict(rows[0], listing_id="3"))
    assert not run(rows, ads, records)


@pytest.mark.parametrize(
    "error", ["baths", "area", "overlap", "few_photos", "property", "same_piece"]
)
def test_reconnection_abstains(error):
    rows, ads, records = example(False)
    if error == "baths":
        rows[1]["half_baths"] = 1
    if error == "area":
        rows[1]["square_feet"] = 900
    if error == "overlap":
        ads[0]["off_day"] = date(2023, 2, 10)
    if error == "same_piece":
        rows[1]["split_unit"] = "1"
    if error in ("few_photos", "property"):
        obj = json.loads(records[1]["raw_listing_json"])
        if error == "property":
            obj["propertyId"] = "q"
        else:
            obj["media"]["photos"][-1] = obj["media"]["photos"][0]
        records[1]["raw_listing_json"] = json.dumps(obj)
    assert not run(rows, ads, records)


def test_missing_source_is_an_error():
    rows, ads, records = example(True)
    with pytest.raises(ValueError, match="capture"):
        run(rows, ads, records[:1])
