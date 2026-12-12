"""Heat inclusion must refer to rent, never a feature or an alternate package."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0heat, heat_claims


@pytest.mark.parametrize(
    "text",
    [
        "Central heat and hot water included.",
        "Rent includes heat, water and cooking gas.",
        "HEAT &amp; HOT WATER ARE INCLUDED.",
        "Rent includes heating.",
        "Heat included. Tenant pays cooking gas.",
    ],
)
def test_positive(text):
    assert heat_claims.heat_included(text)


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "Heating system and gas stove.",
        "Does not include heat.",
        "No heat included",
        "Tenant pays heat. Heat included.",
        "Heat included for the first three months.",
        "All utilities included, heat included.",
        "Heat and electric included.",
        "All utilities are tenant-paid.",
        "Tenant pays all utilities. Heat included.",
        "Heating, hot water and electricity are included.",
        "Heat included in the maintenance.",
        "New heater, hot water included.",
        "Rent includes electric stove, heat extra.",
        "Tenants pay gas and electric , heat and hot water included",
        "Heat included for an additional fee",
        "Heat is separately metered.",
    ],
)
def test_unmarked(text):
    assert not heat_claims.heat_included(text)


def test_last_capture_and_source_integrity(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    file = src / "rows.parquet"
    data = pa.table(
        dict(
            listing_id=["3", "2", "1", "4"], carried_heldout=[True, False, True, False]
        )
    )
    pq.write_table(data, file)
    records = tmp_path / "records.parquet"
    pq.write_table(
        pa.table(
            dict(
                listing_id=[1, 1, 2, 2, 3, 3, 5],
                collected_at=[1, 2, 1, 2, 1, 1, 1],
                last_collected_at=[None, None, 3, None, None, None, None],
                response_id=list(range(7)),
                raw_listing_json=[
                    json.dumps(dict(description=t))
                    for t in [
                        "Heat included",
                        "No utilities included",
                        "Heat is included",
                        "Tenant pays heat",
                        "No heat",
                        "Rent includes heat",
                        "Heat included",
                    ]
                ],
            )
        ),
        records,
    )
    (src / "manifest.json").write_text(
        json.dumps(
            dict(
                rows_sha256=b0heat.sha256(file),
                build=dict(
                    records=dict(path=str(records), sha256=b0heat.sha256(records))
                ),
            )
        )
    )
    (src / "inputs.json").write_text("{}")
    out = tmp_path / "result"
    meta = b0heat.build(src, out)
    assert meta[b0heat.FIELD]["ads"] == 2
    result = pq.read_table(out / "rows.parquet")
    assert result.drop([b0heat.FIELD]).equals(data)
    assert result[b0heat.FIELD].to_pylist() == [True, True, False, False]
    assert (out / "inputs.json").read_text() == "{}"
    with pytest.raises(FileExistsError):
        b0heat.build(src, out)
    with pytest.raises(ValueError, match="already"):
        b0heat.build(out, tmp_path / "again")
    records.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        b0heat.build(src, tmp_path / "wrong")
