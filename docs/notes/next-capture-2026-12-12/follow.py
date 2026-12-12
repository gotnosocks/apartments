"""Check fresh closure evidence without modifying either historical population."""

import json
from pathlib import Path
import sys
import tempfile
import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive-quality-2026-12-12"))
from check import OUTCOMES, sha, read


def compare(db):
    result = {}
    fresh = OUTCOMES / "fresh"
    latest = read(fresh / "market/manifest.json")
    assert latest["market"]["scoring_day"] == "2026-12-12"
    assert latest["rows_sha256"] == sha(fresh / "market/rows.parquet")
    result["registry"] = latest["region"]["registry_sha256"]
    result["new_snapshot"] = latest["build"]["rows"]["sha256"]
    for name, p in [
        ("prior", OUTCOMES / "y-46c28a7"),
        ("follow", fresh / "dec05"),
        ("overnight", fresh / "dec11"),
    ]:
        m = read(p / "manifest.json")
        if name != "prior":
            assert (
                m["later_rows"] == latest["rows_sha256"]
                and m["through"] == "2026-12-12"
            )
        assert sha(p / "outcomes.parquet") == m["outcomes_sha256"]
        db.read_parquet(str(p / "outcomes.parquet")).create_view(name)
        assert db.sql(f"""select count(*),count(distinct listing_id),
           countif((reason='observed')<>(off_day is not null) or
                   (reason='observed')<>(followup_ask is not null) or followup_ask<=0)
           from {name}""").fetchone() == (m["open"], m["open"], 0)
        assert (
            dict(db.sql(f"select reason,count(*) from {name} group by 1").fetchall())
            == m["reasons"]
        )
        result[name] = m
    for key in ("earlier_rows", "earlier_ads", "open", "scoring_day"):
        assert result["prior"][key] == result["follow"][key]
    assert result["prior"]["later_rows"] == result["overnight"]["earlier_rows"]
    assert (
        db.sql("""select count(*) from prior a full join follow b using(listing_id)
            where a.listing_id is null or b.listing_id is null or
               (a.earlier_status,a.prior_response_id) is distinct from (b.earlier_status,b.prior_response_id)""").fetchone()
        == (0,)
    )
    result["updates"] = (
        db.sql("""select a.reason='observed' before_observed,b.reason='observed' after_observed,
        count(*) ads,count(*) filter(a.later_response_id is distinct from b.later_response_id) new_answer,
        count(*) filter(a.reason='observed' and b.reason='observed' and a.followup_ask<>b.followup_ask) changed_ask,
        count(*) filter(a.reason='observed' and b.reason='observed' and a.off_day<>b.off_day) changed_exit
        from prior a join follow b using(listing_id) group by all order by 1,2""")
        .to_arrow_table()
        .to_pylist()
    )
    db.read_parquet(str(OUTCOMES / "market/rows.parquet")).create_view("earlier_market")
    assert (
        db.sql("""select count(*) from overnight a full join (from earlier_market where open) b using(listing_id)
          where a.listing_id is null or b.listing_id is null or a.earlier_status is distinct from b.status""").fetchone()
        == (0,)
    )
    result["changes"] = (
        db.sql("""select a.later_status,count(*) ads,
         count(*) filter(a.followup_ask>b.latest_ask) increased,
         count(*) filter(a.followup_ask<b.latest_ask) decreased
         from overnight a join earlier_market b using(listing_id) where reason='observed'
         group by 1 order by 1""")
        .to_arrow_table()
        .to_pylist()
    )
    return result


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(memory_limit="850MB", threads=1, temp_directory=tmp)
        ) as db,
    ):
        print(json.dumps(compare(db), sort_keys=True, indent=2))
