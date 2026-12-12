"""A clean opt-in build must be deployable without the historical study files."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier.b0data import sha256
from rentfrontier.b0fractional import build


def source(root, ask):
    root.mkdir()
    rows = root / "rows.parquet"
    records = root.parent / "records.parquet"
    layout = pa.table(
        dict(
            listing_id=list("12345678"),
            building=["a"] * 8,
            bedrooms=[2.0] * 8,
            latest_ask=[ask] * 8,
            bed_text=[None, 1.0, None, None, None, None, None, None],
            bed_text_fewer=[False, True, False, False, False, False, False, False],
            bed_text_more=[False, False, True, False, False, False, False, False],
            bed_flex_at=[False, False, False, True, False, False, False, False],
        )
    )
    pq.write_table(layout, rows, row_group_size=3)
    texts = ["1.5 beds"] * 5 + [
        "2 bedrooms",
        "1 bedroom",
        "1.5 BR",
        "2 bedrooms",
        "1 1/2 bedrooms",
        "2 bedrooms",
    ]
    pq.write_table(
        pa.table(
            dict(
                listing_id=[1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 8],
                response_id=list(range(len(texts))),
                collected_at=[1] * 11,
                last_collected_at=[2, 2, 2, 2, 2, 2, 2, 4, 3, 2, 3],
                raw_listing_json=[json.dumps({"description": t}) for t in texts],
            )
        ),
        records,
    )
    (root / "inputs.json").write_text("{}")
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                rows_sha256=sha256(rows),
                build=dict(records=dict(path=str(records), sha256=sha256(records))),
            )
        )
    )
    return layout


@pytest.mark.parametrize("ask", [900, 9700])
def test_unchanged_targets_preserved_flags_and_latest_only(tmp_path, ask):
    src, out = tmp_path / "src", tmp_path / "out"
    old = source(src, ask)
    info = build(src, out)
    assert info["fractional_beds"]["ads"] == 3
    assert info["rows_sha256"] == sha256(out / "rows.parquet")
    new = pq.read_table(out / "rows.parquet")
    assert new["bed_text"].to_pylist() == [1.5, 1.0, None, None, None, 1.5, None, 1.5]
    assert new["bed_text_fewer"].to_pylist() == [
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    changed = ["bed_text", "bed_text_fewer"]
    assert old.drop(changed).equals(new.drop(changed))
    assert pq.read_table(src / "rows.parquet").equals(old)
    assert (out / "inputs.json").read_text() == "{}"
    with pytest.raises(FileExistsError):
        build(src, out)
    with pytest.raises(ValueError, match="already processed"):
        build(out, tmp_path / "second")


def test_changed_source_is_rejected_before_writing(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    source(src, 4000)
    (tmp_path / "records.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        build(src, out)
    assert not out.exists()
