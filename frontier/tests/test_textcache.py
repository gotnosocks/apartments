"""The record cache behind `listing_codes`, `b0bedtext` and `b0textflags`."""

import hashlib
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0bedtext, b0textflags, listing_codes, textcache


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# listing, collected_at, last_collected_at, record. A listing's later record is newer by
# `collected_at`, by `last_collected_at` alone, or tied; one record has no description.
RECORDS = [
    (1, 1.0, 1.0, {"propertyDetails": {"amenities": {"list": ["POOL", "GYM"]}}}),
    (1, 3.0, 3.0, {"propertyDetails": {"amenities": {"list": ["GYM"]}}}),
    (2, 1.0, 5.0, {"propertyDetails": {"amenities": {"list": ["ELEVATOR"]}}}),
    (2, 2.0, 2.0, {"propertyDetails": {"amenities": {"list": []}}}),
    (3, 1.0, 1.0, {"propertyDetails": {"amenities": {"list": ["POOL"]}}}),
    (4, 1.0, 1.0, {"description": "Income restricted at 130% AMI."}),
    (5, 1.0, 1.0, {"description": "Bright studio with a shared bathroom."}),
    (6, 1.0, 1.0, {}),
    (7, 1.0, 1.0, {"description": "Massive flex 2 bedroom with a king bed."}),
]


def _records(tmp_path, records=RECORDS, row_group_size=3):
    path = tmp_path / "records.parquet"
    raws = [
        r if isinstance(r, str) else json.dumps(r, sort_keys=True)
        for r in (record for _, _, _, record in records)
    ]
    pq.write_table(
        pa.table(
            {
                "listing_id": [r[0] for r in records],
                "collected_at": [r[1] for r in records],
                "last_collected_at": [r[2] for r in records],
                "record_sha256": [_sha(raw) for raw in raws],
                "raw_listing_json": raws,
            }
        ),
        path,
        row_group_size=row_group_size,
    )
    return path


def test_candidates_pick_the_running_latest(tmp_path):
    rows = textcache.candidates(_records(tmp_path))
    assert [(row[0], row[1]) for row in rows] == [
        ("1", 1.0),
        ("1", 3.0),
        ("2", 1.0),
        ("2", 2.0),
        ("3", 1.0),
        ("4", 1.0),
        ("5", 1.0),
        ("6", 1.0),
        ("7", 1.0),
    ]
    # A row older than its listing's latest so far is no candidate.
    assert textcache.candidates(_records(tmp_path), {"9"}) == []


def test_listing_codes_cache_matches_the_uncached_scan(tmp_path, monkeypatch):
    records = _records(tmp_path)
    cached, cached_codes = listing_codes.scan(records)
    assert textcache.directory() is not None
    monkeypatch.setenv(textcache.ENV, "off")
    plain, plain_codes = listing_codes.scan(records)

    pd.testing.assert_frame_equal(cached, plain)
    assert {k: c.bit for k, c in cached_codes.items()} == {
        k: c.bit for k, c in plain_codes.items()
    }

    # The second run reads no raw record: everything it needs is in the cache.
    monkeypatch.setenv(textcache.ENV, str(tmp_path / "text-cache"))
    cache = textcache.Cache(
        "listing-codes", textcache.code_digest(listing_codes.__file__)
    )
    assert cache.path.is_file()
    monkeypatch.setattr(
        textcache, "batches", lambda *a, **k: pytest.fail("read the records file")
    )
    again, again_codes = listing_codes.scan(records)
    pd.testing.assert_frame_equal(again, plain)
    assert {k: c.bit for k, c in again_codes.items()} == {
        k: c.bit for k, c in plain_codes.items()
    }


def test_listing_codes_reads_every_row_when_a_candidate_is_not_json(
    tmp_path, monkeypatch
):
    records = _records(
        tmp_path,
        [
            (1, 1.0, 1.0, {"propertyDetails": {"amenities": {"list": ["POOL"]}}}),
            (1, 2.0, 2.0, "not-json"),
            (1, 3.0, 3.0, {"propertyDetails": {"amenities": {"list": ["GYM"]}}}),
        ],
    )
    monkeypatch.setenv(textcache.ENV, "off")
    plain, plain_codes = listing_codes.scan(records)
    monkeypatch.setenv(textcache.ENV, str(tmp_path / "text-cache"))
    got, got_codes = listing_codes.scan(records)
    pd.testing.assert_frame_equal(got, plain)
    assert {k: c.bit for k, c in got_codes.items()} == {
        k: c.bit for k, c in plain_codes.items()
    }


@pytest.mark.parametrize(
    "module,name", [(b0bedtext, "latest_reads"), (b0textflags, "latest_flags")]
)
def test_b0_text_cache_matches_the_uncached_read(tmp_path, monkeypatch, module, name):
    records = _records(tmp_path)
    ids = {"1", "2", "3", "4", "5", "6", "7", "8"}
    read = getattr(module, name)
    cached = read(records, ids)
    monkeypatch.setenv(textcache.ENV, "off")
    plain = read(records, ids)
    if isinstance(plain, pd.DataFrame):
        pd.testing.assert_frame_equal(cached, plain)
    else:
        assert cached == plain

    monkeypatch.setenv(textcache.ENV, str(tmp_path / "text-cache"))
    monkeypatch.setattr(
        textcache, "batches", lambda *a, **k: pytest.fail("read the records file")
    )
    again = read(records, ids)
    if isinstance(plain, pd.DataFrame):
        pd.testing.assert_frame_equal(again, plain)
    else:
        assert again == plain


def test_a_records_file_without_hashes_reads_uncached(tmp_path, monkeypatch):
    path = tmp_path / "old.parquet"
    pq.write_table(
        pa.table(
            {
                "listing_id": [1, 1],
                "collected_at": [1.0, 2.0],
                "raw_listing_json": [
                    json.dumps({"description": "Income restricted at 130% AMI."}),
                    json.dumps({"description": "Bright studio."}),
                ],
            }
        ),
        path,
    )
    monkeypatch.setattr(
        textcache, "batches", lambda *a, **k: pytest.fail("read the records file")
    )
    frame = b0textflags.latest_flags(path, {"1"})
    assert len(frame) == 1 and not frame.income_restricted_v2.item()


def test_the_cache_turns_off(monkeypatch):
    for value in ("", "off", "none", "disable"):
        monkeypatch.setenv(textcache.ENV, value)
        assert textcache.directory() is None
        assert not textcache.Cache("x", "0" * 64).enabled
    monkeypatch.delenv(textcache.ENV)
    assert textcache.directory() == textcache.DEFAULT_DIR


def test_the_cache_merges_another_runs_rows(tmp_path, monkeypatch):
    monkeypatch.setenv(textcache.ENV, str(tmp_path / "cache"))
    first = textcache.Cache("demo", "a" * 64)
    first.update({"a": [1, None], "b": [2]})
    second = textcache.Cache("demo", "a" * 64)
    second.update({"b": [3], "c": [True, 1.5]})
    assert textcache.Cache("demo", "a" * 64).load() == {
        "a": [1, None],
        "b": [3],
        "c": [True, 1.5],
    }
    assert not list((tmp_path / "cache").glob("*.tmp"))


@pytest.mark.parametrize("reversed_rows", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_recapture_wins_in_codes_and_direct_readers(
    tmp_path, monkeypatch, reversed_rows, cache
):
    from rentfrontier import building_gym, unit_features

    featured = {
        "propertyDetails": {
            "amenities": {"list": ["GYM"]},
            "features": {"list": ["DISHWASHER"]},
        }
    }
    rows = [
        (1, 1.0, 5.0, featured),
        (1, 3.0, 3.0, {}),
        (2, 6.0, None, featured),
        (2, 5.0, 4.0, {}),
        (3, None, 4.0, featured),
        (3, None, None, {}),
        (4, None, None, featured),
        (5, 1.0, 1.0, {}),
    ]
    if reversed_rows:
        rows.reverse()
    path = _records(tmp_path, rows, row_group_size=1)
    if not cache:
        monkeypatch.setenv(textcache.ENV, "off")
    t, c = listing_codes.scan(path)
    assert t.set_index("listing_id").collected_at.to_dict() == {
        "1": 5.0,
        "2": 6.0,
        "3": 4.0,
        "5": 1.0,
    }
    codes = tmp_path / "codes.parquet"
    listing_codes.expand(t, c).to_parquet(codes)
    direct = building_gym.amenities(path)
    assert direct.set_index("listing_id").gym.to_dict() == {
        "1": True,
        "2": True,
        "3": True,
        "5": False,
    }
    pd.testing.assert_frame_equal(direct, building_gym.amenities(codes=codes))
    dish = unit_features.dishwashers(path)
    assert dish.to_dict() == {"1": 1.0, "2": 1.0, "3": 1.0, "5": 0.0}
    pd.testing.assert_series_equal(dish, unit_features.dishwashers(codes=codes))


def test_recapture_tie_and_invalid_newer_record(tmp_path, monkeypatch):
    path = _records(
        tmp_path,
        [
            (1, 1.0, 5.0, {"media": {"photos": ["one"]}}),
            (1, 2.0, 5.0, {}),
            (1, 3.0, 6.0, "{broken"),
        ],
        row_group_size=1,
    )
    for enabled in (str(tmp_path / "cache"), "off"):
        monkeypatch.setenv(textcache.ENV, enabled)
        frame, _ = listing_codes.scan(path)
        assert frame.collected_at.tolist() == [5.0] and frame.photos.tolist() == [1]


def test_encoded_cache_keeps_only_hits_and_merges_across_batches(tmp_path, monkeypatch):
    monkeypatch.setenv(textcache.ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(textcache, "BATCH", 2)
    monkeypatch.setattr(textcache, "RAW_BATCH", 2)
    cache = textcache.Cache("codes", "b" * 64)
    records = _records(tmp_path)
    rows = textcache.candidates(records, times=textcache.CAPTURE_TIMES)
    cache.update({"unrelated": [True]})
    cold = textcache.parsed(
        records, rows, cache, listing_codes.parse_codes, encoded=True
    )
    assert set(cold) == {sha for _, _, sha in rows}
    assert all(isinstance(x, str) for x in cold.values())
    assert cache.load() == {
        "unrelated": [True],
        **{k: json.loads(v) for k, v in cold.items()},
    }
    assert pq.ParquetFile(cache.path).num_row_groups > 1
    # Broken entries are misses even when the reader defers JSON expansion.
    key = rows[-1][-1]
    cache._write({**cold, key: "["})
    seen = []

    def parse(raw):
        seen.append(_sha(raw))
        return listing_codes.parse_codes(raw)

    fixed = textcache.parsed(records, rows, cache, parse, encoded=True)
    assert seen == [key]
    assert fixed == cold
    assert cache.load(encoded=True) == cold


def test_worker_cache_does_not_lose_transient_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(textcache, "PARALLEL_ABOVE", 0)
    monkeypatch.setattr(textcache, "RAW_BATCH", 2)
    records = _records(
        tmp_path,
        [
            (1, 1.0, 1.0, {"propertyDetails": {"features": {"list": ["OLD"]}}}),
            (2, 2.0, 2.0, {}),
            (1, 3.0, 3.0, {"propertyDetails": {"features": {"list": ["NEW"]}}}),
        ],
    )
    cached, codes = listing_codes.scan(records)
    assert codes["feat"].bit == {"OLD": 0, "NEW": 1}
    assert cached.mask_feat.tolist() == [2, 0]
    again, again_codes = listing_codes.scan(records)
    assert again_codes["feat"].bit == codes["feat"].bit
    pd.testing.assert_frame_equal(cached, again)
