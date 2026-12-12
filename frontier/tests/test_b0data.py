"""The rental price date must use the same source build as the target."""

import json

import duckdb
import pandas as pd
import pytest

from rentfrontier import b0data


def snapshot(tmp_path):
    state = tmp_path / "state.duckdb"
    models = {}
    with duckdb.connect(str(state)) as c:
        for schema in ("analysis", "ads"):
            c.execute(f"create schema sqlmesh__{schema}")
            c.execute(f"create schema {schema}")
        for model, columns in [
            ("analysis.latest_ask", "'latest' as how,1900 first_ask,2100 latest_ask"),
            ("analysis.latest_change", "1900 near_first"),
            ("ads.kept_changes", "'2024-01-10' as day, 1 n, 2100 price"),
        ]:
            schema, name = model.split(".")
            physical = f"sqlmesh__{schema}.{schema}__{name}__123"
            c.execute(f"create table {physical} as select '1' listing_id,{columns}")
            # Current names exist but no longer refer to this historical build.
            c.execute(f"create view {model} as select * from {physical} where false")
            models[model] = {"table": "pipeline." + physical, "rows": 1}
    line = {"models": models}
    for key, values in {
        "rows": dict(
            building="a",
            split_unit="a-1",
            neighbourhood="test",
            price_at=pd.Timestamp("2024-01-01"),
            latest_ask=2100,
            bedrooms=1,
            full_baths=1,
            half_baths=0,
        ),
        "ads_file": dict(furnished=False, short_term=False),
        "records": dict(
            collected_at=1705000000.0,
            last_collected_at=1705000000.0,
            raw_listing_json="{}",
        ),
    }.items():
        path = tmp_path / f"{key}.parquet"
        pd.DataFrame([dict(listing_id="1", **values)]).to_parquet(path)
        line[key] = {"path": path.name, "sha256": b0data.sha256(path), "rows": 1}
    return state, line


def test_older_build_uses_own_price_history(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    state, line = snapshot(tmp_path)
    newer = line | {"rows": {"sha256": "new"}}
    (tmp_path / "catalog.ndjson").write_text(
        json.dumps(line) + "\n" + json.dumps(newer) + "\n"
    )
    out = tmp_path / "b0"
    manifest = b0data.build(out, state, tmp_path, tmp_path / "rows.parquet")
    frame = pd.read_parquet(out / "rows.parquet")
    assert frame.latest_day.astype(str).tolist() == ["2024-01-10"]
    assert frame.latest_day_how.tolist() == ["change"]
    assert manifest["price_tables"] == {
        k: v["table"] for k, v in line["models"].items()
    }


@pytest.mark.parametrize(
    "failure", ["missing", "wrong_model", "wrong_count", "expired"]
)
def test_unavailable_history_does_not_fall_back_to_live_views(
    tmp_path, monkeypatch, failure
):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    state, line = snapshot(tmp_path)
    models = line["models"]
    if failure == "missing":
        del models["analysis.latest_ask"]
    elif failure == "wrong_model":
        models["analysis.latest_ask"] = models["analysis.latest_change"]
    elif failure == "wrong_count":
        models["analysis.latest_change"]["rows"] = 2
    else:
        models["ads.kept_changes"]["table"] += "4"
    (tmp_path / "catalog.ndjson").write_text(json.dumps(line) + "\n")
    out = tmp_path / "b0"
    with pytest.raises((ValueError, duckdb.CatalogException)):
        b0data.build(out, state, tmp_path)
    assert not out.exists()
