"""The scoped candidate stays replayable and fails closed on stale joins."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0mbq
from rentfrontier.b0data import sha256


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "textflags"
    bed = tmp_path / "bedtext"
    bed.mkdir()
    src.mkdir()
    reg = tmp_path / "registry.parquet"
    pq.write_table(
        pa.table(
            {"building": list("abcde"), "bbl": [f"{i}000020123" for i in range(1, 6)]}
        ),
        reg,
    )
    rows = tmp_path / "pipeline.parquet"
    rows.write_bytes(b"pinned source")
    ids = ["c", "b", "d", "a", "e", "c"]
    flags = [False] * len(ids)
    frame = pa.table(
        {
            "listing_id": list("987654"),
            "building": ids,
            "bed_text": [None, 2, 0, 3, None, 1],
            "bed_text_fewer": flags,
            "bed_text_more": flags,
            "bed_flex_at": flags,
            "income_restricted_v2": flags,
            "shared_space_v2": flags,
            "status": [
                "ACTIVE",
                "ACTIVE",
                None,
                "RENTED",
                "ACTIVE",
                "TEMPORARILY_OFF_MARKET",
            ],
            "open": [True, True, False, False, True, True],
            "description_known": [True, True, False, True, True, True],
            "latest_day_how": ["change", "change", None, "row", "row", "change"],
        }
    ).replace_schema_metadata({"origin": "test"})
    pq.write_table(frame, src / "rows.parquet")
    pq.write_table(frame.slice(0, 1), src / "set_aside.parquet")
    pq.write_table(
        frame.drop(["shared_space_v2", "income_restricted_v2"]), bed / "rows.parquet"
    )
    inputs = {f"rentfrontier.{k}.REGISTRY": str(reg) for k in b0mbq.REGISTRIES}
    inputs["rentfrontier.unit_features.ROWS"] = str(rows)
    age = tmp_path / "age"
    age.mkdir()
    inputs["rentfrontier.building_zones_age.AGE_SNAPSHOT"] = str(age)
    (age / "provenance.json").write_text(
        json.dumps({"registry": str(reg), "attrs": str(tmp_path / "attrs.parquet")})
    )
    (tmp_path / "provenance.json").write_text(
        json.dumps({"inputs": {str(reg): sha256(reg), str(rows): sha256(rows)}})
    )
    m = {
        "rows": len(ids),
        "rows_sha256": sha256(bed / "rows.parquet"),
        "build": {"rows": {"path": str(rows), "sha256": sha256(rows)}},
        "market": {"inputs": inputs, "backtest": False, "open": 4, "set_aside": 1},
        "bedtext": {"listings_read": 6},
        "flags": {"description_known": 5},
    }
    (bed / "manifest.json").write_text(json.dumps(m))
    for d in (src, bed):
        (d / "inputs.json").write_text(json.dumps(inputs, indent=2))
    m["textflags"] = {"source": str(bed), "source_rows_sha256": m["rows_sha256"]}
    m["rows_sha256"] = sha256(src / "rows.parquet")
    (src / "manifest.json").write_text(json.dumps(m))
    return src, tmp_path / "out", reg, bed, rows


def test_order_counts_and_lineage(source):
    src, out, reg, bed, rows = source
    before = (src / "manifest.json").read_bytes()
    m = b0mbq.build(src, out, bedtext=bed, pipeline_rows=rows)
    got = pq.read_table(out / "rows.parquet")
    assert got.equals(
        pq.read_table(src / "rows.parquet").take([0, 2, 3, 5]), check_metadata=True
    )
    assert m["market"]["open"] == 2
    assert m["market"]["status"] == {
        "ACTIVE": 1,
        "TEMPORARILY_OFF_MARKET": 1,
        "RENTED": 1,
        "missing": 1,
    }
    assert m["latest_day_how"] == {"change": 2, "row": 1}
    assert m["flags"] == {"description_known": 3}
    assert m["rows"] == 4 and m["rows_sha256"] == sha256(out / "rows.parquet")
    assert m["mbq_filter"]["dropped_rows"] == 2
    assert m["mbq_filter"]["registry_sha256"] == sha256(reg)
    assert m["mbq_filter"]["source_counts"] == {"1": 1, "2": 1, "3": 2, "4": 1, "5": 1}
    assert m["bedtext"]["listings_read"] == 6
    for name in ("inputs.json", "set_aside.parquet"):
        assert (out / name).read_bytes() == (src / name).read_bytes()
    assert (src / "manifest.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        b0mbq.build(src, out)
    with pytest.raises(ValueError, match="already processed"):
        b0mbq.build(out, out.parent / "again")


@pytest.mark.parametrize(
    "problem", ["duplicate", "unknown", "malformed", "missing", "all outside"]
)
def test_invalid_registry_leaves_no_output(source, problem):
    src, out, reg, _, _ = source
    table = pq.read_table(reg).to_pydict()
    if problem == "duplicate":
        table["building"][0] = "d"
    elif problem == "unknown":
        table["building"][0] = "other"
    elif problem == "all outside":
        table["bbl"] = ["2000020123"] * 5
    else:
        table["bbl"][0] = None if problem == "missing" else "1x"
    pq.write_table(pa.table(table), reg)
    path = reg.parent / "provenance.json"
    info = json.loads(path.read_text())
    info["inputs"][str(reg)] = sha256(reg)
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        b0mbq.build(src, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "problem",
    ["count", "digest", "inputs", "pointers", "parent", "pipeline", "backtest", "open"],
)
def test_stale_artifacts(source, problem):
    src, out, _, bed, rows = source
    m = json.loads((src / "manifest.json").read_text())
    if problem == "count":
        m["rows"] += 1
    elif problem == "digest":
        m["rows_sha256"] = "stale"
    elif problem == "inputs":
        (src / "inputs.json").write_text("{}")
    elif problem == "pointers":
        m["market"]["inputs"]["rentfrontier.two_zone.REGISTRY"] = "other"
        (src / "inputs.json").write_text(json.dumps(m["market"]["inputs"]))
    elif problem == "parent":
        (bed / "rows.parquet").write_bytes(b"new")
    elif problem == "pipeline":
        rows.write_bytes(b"changed")
    elif problem == "backtest":
        m["market"]["backtest"] = True
    elif problem == "open":
        frame = pq.read_table(src / "rows.parquet")
        pq.write_table(
            frame.set_column(
                frame.schema.get_field_index("open"), "open", pa.array([False] * 6)
            ),
            src / "rows.parquet",
        )
        m["rows_sha256"] = sha256(src / "rows.parquet")
    (src / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        b0mbq.build(src, out, bedtext=bed, pipeline_rows=rows)
    assert not out.exists()


@pytest.mark.parametrize("file", ["reg", "bed", "pipeline"])
def test_implicit_pins_check_bytes(source, file):
    src, out, reg, bed, rows = source
    target = {"reg": reg, "bed": bed / "rows.parquet", "pipeline": rows}[file]
    target.write_bytes(b"replaced file at same path")
    with pytest.raises(ValueError, match="snapshot|source|build"):
        b0mbq.build(src, out)
    assert not out.exists()
