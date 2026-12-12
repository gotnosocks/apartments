import json
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0annual
from rentfrontier import building_zones_kitchen_sink as design
from rentfrontier.b0data import sha256


def dataset(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    ids = ["3", "2", "1", "4", "5"]
    pq.write_table(
        pa.table({"listing_id": ids, "latest_ask": [1.0, 2.0, 3.0, 4.0, 5.0]}),
        src / "rows.parquet",
    )
    rows = tmp_path / "source.parquet"
    pq.write_table(
        pa.table(
            {
                "listing_id": ["1", "2", "3", "4", "5"],
                "months_free": [None, None, 0, None, None],
                "lease_term": [None, None, None, 12, None],
            }
        ),
        rows,
    )
    records = tmp_path / "records.parquet"

    def event(i, content, d, last):
        return dict(
            listing_id=i,
            response_id=str(d),
            raw_listing_json=json.dumps({"description": content}),
            collected_at=date(2025, 1, d),
            last_collected_at=date(2025, 1, last),
        )

    offer = "Net effective rent based on one month free on a 12 month lease."
    pq.write_table(
        pa.Table.from_pylist(
            [
                event(1, offer, 1, 4),
                event(1, "nothing", 2, 2),
                event(2, offer, 1, 1),
                event(2, "withdrawn", 2, 2),
                event(3, offer, 1, 1),
                event(4, offer, 1, 1),
                event(5, offer.replace("12 month", "24 month"), 1, 1),
            ]
        ),
        records,
    )
    manifest = dict(
        rows_sha256=sha256(src / "rows.parquet"),
        build={
            k: dict(path=str(v), sha256=sha256(v))
            for k, v in [("rows", rows), ("records", records)]
        },
    )
    (src / "manifest.json").write_text(json.dumps(manifest))
    (src / "inputs.json").write_text(
        json.dumps({"rentfrontier.building_zones_floor_asof3.ROWS": str(rows)})
    )
    return src


def test_latest_record_and_non_overwriting(tmp_path):
    src = dataset(tmp_path)
    dst = tmp_path / "out"
    result = b0annual.build(src, dst)
    assert result["annual_offers"]["offers"] == 1
    before = pq.read_table(src / "rows.parquet")
    after = pq.read_table(dst / "rows.parquet")
    assert before.equals(after.select(before.column_names))
    assert after[b0annual.COLUMN].to_pylist() == [None, None, 1.0, None, None]
    assert sha256(dst / "rows.parquet") == result["rows_sha256"]
    assert sha256(src / "inputs.json") == sha256(dst / "inputs.json")
    with pytest.raises(FileExistsError):
        b0annual.build(src, dst)
    with pytest.raises(ValueError, match="already built"):
        b0annual.build(dst, tmp_path / "twice")


def test_source_drift_is_rejected(tmp_path):
    src = dataset(tmp_path)
    (tmp_path / "records.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source records"):
        b0annual.build(src, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def columns(offers=None):
    frame = pd.DataFrame(dict(listing_id=["b", "a", "d", "c"], bedrooms=[2] * 4))
    if offers is not None:
        frame[b0annual.COLUMN] = offers
    codes = pd.DataFrame(
        dict(
            listing_id=list("abcd"),
            states_features=0,
            rooms=3,
            photos=2,
            floorplans=0,
            videos=0,
            tour3d=0,
            source_type="FEED",
        )
    )
    extras = pd.DataFrame(
        dict(
            listing_id=list("abcd"),
            months_free=[1, None, 0, None],
            lease_term=[12, None, None, 12],
            window_exposures=None,
            pet_policy=None,
        )
    )
    return design.ad_columns(
        frame, codes, extras, np.array([False, True, True, True]), np.zeros(4)
    )


def test_only_own_months_changes():
    names, before = columns()
    _, noop = columns([np.nan] * 4)
    assert np.array_equal(before, noop)
    after_names, after = columns([1.5, None, None, None])
    assert names == after_names
    i = names.index("ad:months_free")
    assert before[:, i].tolist() == [0, 1, 0, 0]
    assert after[:, i].tolist() == [1.5, 1, 0, 0]
    assert np.argwhere(before != after).tolist() == [[0, i]]


@pytest.mark.parametrize(
    "index,v", [(1, 1), (2, 2), (3, 3), (0, -1), (0, 0.25), (0, 8)]
)
def test_conflicting_or_invalid_offer(index, v):
    data = [np.nan] * 4
    data[index] = v
    with pytest.raises(ValueError, match="conflicting annual"):
        columns(data)
