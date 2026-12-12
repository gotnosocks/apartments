"""Optional floor text must be local to one ad and come from a verifiable capture."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0floorclaims as builder
from rentfrontier import building_zones_kitchen_sink as ks
from rentfrontier import floor_claims as parser


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("FIFTH-floor sunny studio!", 5),
        ("1st floor apartment with outdoor space", 1),
        ("<b>31st</b> floor condo", 31),
        ("11th floor walk-up apartment", 11),
        ("A forty second floor unit", None),
        ("A 11st floor unit", None),
        ("91st floor apartment", None),
        ("Gym on the third floor", None),
        ("Other apartments include a third floor unit", None),
        ("Second floor apartment with a third floor bedroom", None),
        ("Second floor apartment, one flight up", None),
        ("First floor unit in a duplex", None),
        ("Views from the 5th floor apartment", None),
        ("Apartments are located on the third floor", None),
        ("This apartment is on the fourth floor", None),
        ("Located on the first floor.", None),
        ("Sixth floor walkup", None),
        (None, None),
    ],
)
def test_only_direct(text, level):
    assert parser.direct_floor(text) == level


@pytest.mark.parametrize(
    "label", ["apt-garden", "unit-PH-A", "lower", "G", "LL2", "ground", "bsmt"]
)
def test_special(label):
    assert not parser.eligible_label("https://x/unit/" + label)


def test_build(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    ads = tmp_path / "ads.parquet"
    records = tmp_path / "records.parquet"
    ids = list("12345678")
    missing = "unresolved_or_conflicting_capture_labels"
    pq.write_table(
        pa.table(
            dict(
                listing_id=ids,
                page=["https://x/a"] * 4 + ["https://x/ph2"] + ["https://x/b"] * 3,
                building_floor_count=[3, 4, 1, None, 4, 4, 4, 3],
                floor_status=[missing] * 5 + ["above_cap", missing, missing],
                listed_floor=[None, 1, None, None, None, None, None, None],
            )
        ),
        ads,
    )
    pq.write_table(
        pa.table(
            dict(
                listing_id=[1, 1, 2, 3, 4, 5, 6, 7, 8, 8],
                response_id=list(range(10)),
                collected_at=[1, 2, 2, 2, 2, 2, 2, 2, 1, 1],
                last_collected_at=[None] * 8 + [4, 2],
                raw_listing_json=[
                    json.dumps(dict(description=f"{n} floor unit"))
                    for n in ["1st"] + ["3rd"] * 6 + ["5th", "2nd", "3rd"]
                ],
            )
        ),
        records,
    )
    original = pa.table(dict(listing_id=ids[::-1], carried_heldout=[True, False] * 4))
    pq.write_table(original, src / "rows.parquet")
    (src / "inputs.json").write_text("{}")
    manifest = dict(
        build={
            k: dict(path=str(p), sha256=builder.sha256(p))
            for k, p in [("rows", ads), ("records", records)]
        },
        rows_sha256=builder.sha256(src / "rows.parquet"),
    )
    (src / "manifest.json").write_text(json.dumps(manifest))
    dest = tmp_path / "experiment"
    meta = builder.build(src, dest)
    assert meta["floor_claims"]["ads"] == 2
    table = pq.read_table(dest / "rows.parquet")
    assert table["text_floor"].to_pylist() == [2, None, None, None, None, None, None, 3]
    assert table.drop(["text_floor"]).equals(original)
    assert (dest / "inputs.json").read_text() == "{}"
    with pytest.raises(FileExistsError):
        builder.build(src, dest)
    with pytest.raises(ValueError, match="already processed"):
        builder.build(dest, tmp_path / "again")
    records.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differ"):
        builder.build(src, tmp_path / "another")


@dataclasses.dataclass
class Dummy:
    names: list
    x: np.ndarray
    site: np.ndarray
    count: dict


def design(values):
    lid = list("abcd")
    frame = pd.DataFrame(
        dict(
            listing_id=lid,
            building="x",
            unit_id=lid,
            bedrooms=1,
            full_baths=1,
            price_at=pd.date_range("2020-01-01", periods=4, tz="UTC"),
        )
    )
    if values is not None:
        frame["text_floor"] = values
    ads = pd.DataFrame(
        dict(
            listing_id=lid,
            page=["x/2a", "x/a", "x/ph", "x/b"],
            listed_floor=[2, np.nan, np.nan, np.nan],
            building_floor_count=8.0,
            square_feet=500,
            elevator=False,
            doorman_type=None,
        )
    )
    amenities = pd.DataFrame(dict(listing_id=lid, states=False, gym=False))
    lots = pd.DataFrame(dict(bldgclass=["C"], numfloors=[np.nan]), index=["x"])
    names = [*ks.BASE_COLUMNS, *ks.FLOOR_COLUMNS]
    d = Dummy(names, np.zeros((4, len(names))), np.zeros(4, dtype=int), {})
    out = ks.asof_base(
        d, frame, np.array([True, True, True, False]), ads, amenities, lots
    )
    return pd.DataFrame(out.x, columns=names)


def test_no_spill_to_height_or_other_rows():
    unchanged = design(None)
    assert unchanged.equals(design([np.nan] * 4))
    trial = design([np.nan, 5, np.nan, 1])
    assert trial.iloc[[0, 2]].equals(unchanged.iloc[[0, 2]])
    assert trial["unit:walkup_f2"].tolist() == [1, 0, 1, 0]
    assert trial["unit:walkup_f5"].tolist() == [0, 1, 0, 0]
    assert trial["unit:walkup_floor_unknown"].tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize(
    ("i", "value"), [(0, 2), (2, 3), (1, 0), (1, 9), (1, 2.5), (1, np.inf)]
)
def test_invalid_value(i, value):
    values = [np.nan] * 4
    values[i] = value
    with pytest.raises(ValueError, match="text_floor"):
        design(values)
