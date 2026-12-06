import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import api_records, leaderboard, textcache


@pytest.fixture(autouse=True)
def _no_lot_registry(monkeypatch):
    """Paired SEs in tests are iid unless a test gives rows their lots: the
    real lot lookup loads the whole dataset and the NB8 registry."""
    monkeypatch.setattr(leaderboard, "_row_lots", lambda: None)


@pytest.fixture(autouse=True)
def _text_cache_in_tmp(tmp_path, monkeypatch):
    """The text caches of `listing_codes`, `b0bedtext` and `b0textflags` stay in the test's
    folder, never in the machine's shared cache."""
    monkeypatch.setenv(textcache.ENV, str(tmp_path / "text-cache"))


@pytest.fixture
def records_catalog(tmp_path, monkeypatch):
    """A writer of pipeline datasets under tmp_path, with `api_records` reading them.

    `write(rows, ads=None)` writes a records file of `rows` (listing_id, collected_at, an
    optional last_collected_at and response_id, and the record as a dict) and an ads file of
    `ads` (listing_id, optional exclusion_reasons and other columns such as building), then
    appends a clean build's catalog line for them and returns it. Without `ads`, the ads file
    lists each listing of `rows` with no exclusion reasons. As in the pipeline's ads file,
    listing_id is text and exclusion_reasons a list of text."""
    monkeypatch.setattr(api_records, "DATASETS", tmp_path)

    def write(rows, ads=None):
        texts = [
            json.dumps(
                r["record"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            for r in rows
        ]
        table = pa.table(
            {
                "listing_id": pa.array([r["listing_id"] for r in rows], pa.int64()),
                "collected_at": [float(r["collected_at"]) for r in rows],
                "last_collected_at": [
                    float(r.get("last_collected_at", r["collected_at"])) for r in rows
                ],
                "response_id": pa.array(
                    [r.get("response_id", i) for i, r in enumerate(rows)], pa.int64()
                ),
                "listing_type": ["rental"] * len(rows),
                "record_sha256": [
                    hashlib.sha256(t.encode()).hexdigest() for t in texts
                ],
                "raw_listing_json": texts,
            }
        )
        if ads is None:
            ads = [
                {"listing_id": i} for i in dict.fromkeys(r["listing_id"] for r in rows)
            ]
        reasons = pa.array(
            [a.get("exclusion_reasons", []) for a in ads], pa.list_(pa.string())
        )
        ads_table = pa.Table.from_pylist(
            [
                dict(a, listing_id=str(a["listing_id"]), exclusion_reasons=None)
                for a in ads
            ]
        )
        ads_table = ads_table.set_column(
            ads_table.schema.get_field_index("exclusion_reasons"),
            "exclusion_reasons",
            reasons,
        )
        line = {"built": "2026-10-16T00:00:00+00:00", "code": {"clean": True}}
        files = [("records", "records", table), ("ads_file", "ads", ads_table)]
        for key, stem, data in files:
            path = tmp_path / f"{stem}-{len(rows)}.parquet"
            pq.write_table(data, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            line[key] = {"path": path.name, "sha256": digest, "rows": data.num_rows}
        with open(tmp_path / "catalog.ndjson", "a") as f:
            f.write(json.dumps(line) + "\n")
        return line

    return write
