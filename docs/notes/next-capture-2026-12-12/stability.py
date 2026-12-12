"""Follow frozen outcomes across two successive evaluation dates. Never pool samples."""

import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen-market-2026-12-12"))
sys.path.insert(0, str(HERE.parents[2] / "ops/pipeline"))
from crosscheck import check, PIPELINE, sha256
from compare import SNAPSHOTS
from exit_revisions import bind
from row_changes import resolve
from intraday import D, F


def sources(db):
    db.sql(f"attach '{PIPELINE}/state/pipeline.duckdb' as pipeline (read_only)")
    expected = json.loads((HERE / "refresh.json").read_text())["new"]
    path = PIPELINE / "datasets" / "rows-e6deb79ae55ebdd2.parquet"
    entry = resolve(path)[2]
    assert entry["rows"]["sha256"] == expected["rows"]
    assert entry["ads_file"]["sha256"] == expected["ads"]
    assert entry["models"]["ads.answers"]["table"] == expected["answers"]
    bind(db, entry)
    db.sql("create temp view market as from v_market")
    db.sql("create temp view answers as from v_answers")
    return expected["ads"]


def compare(db, code, sha):
    old = D / ("y-" + code)
    now = F / ("y-" + code if code != "46c28a7" else "dec05")
    a, b = [json.loads((path / "manifest.json").read_text()) for path in (old, now)]
    for key in ("earlier_rows", "earlier_ads", "scoring_day", "open"):
        assert a[key] == b[key]
    assert (
        a["later_ads"] == json.loads((HERE / "refresh.json").read_text())["old"]["ads"]
    )
    assert sha256(old / "outcomes.parquet") == a["outcomes_sha256"]
    result = check(db, now, sha)
    result["snapshot"] = code
    for key in ("earlier_terminal", "paused", "reopened"):
        assert result[key] == 0
    db.sql(f"create or replace temp view x as from '{old}/outcomes.parquet'")
    assert db.sql("""select count(*),count(distinct listing_id),
           countif((x.prior_response_id,x.earlier_status) is distinct from
                   (y.prior_response_id,y.earlier_status) or x.listing_id is null or y.listing_id is null)
           from x full join y using(listing_id)""").fetchone() == (
        a["open"],
        a["open"],
        0,
    )
    db.sql("""create or replace temp table transitions as
          select x.listing_id, x.later_status before_status,y.later_status after_status,y.reason,
             x.reason='observed' prior_ok, y.reason='observed' final_ok,
             x.later_response_id is distinct from y.later_response_id updated,
             x.followup_ask is distinct from y.followup_ask new_ask,
             x.off_day is distinct from y.off_day new_exit
          from x join y using(listing_id)""")
    q = db.sql("""select countif(prior_ok) previous,
          countif(prior_ok and final_ok and not updated) carried,
          countif(prior_ok and final_ok and updated) recaptured,
          countif(prior_ok and final_ok and (new_ask or new_exit)) changed_value,
          countif(not prior_ok and final_ok) added,
          countif(prior_ok and not final_ok) removed,
          countif(prior_ok and not final_ok and after_status='ACTIVE' and updated) back_active
          from transitions""")
    counts = dict(zip(q.columns, q.fetchone(), strict=True))
    assert (
        counts["previous"]
        == a["reasons"]["observed"]
        == counts["carried"] + counts["recaptured"] + counts["removed"]
    )
    assert (
        result["observed"] == counts["carried"] + counts["recaptured"] + counts["added"]
    )
    reasons = (
        db.sql("""select before_status,after_status,reason,updated,count(*) ads from transitions
          where prior_ok and not final_ok group by all order by 1,2,3,4""")
        .to_arrow_table()
        .to_pylist()
    )
    return dict(**result, **counts, withdrawn=reasons, sha256=b["outcomes_sha256"])


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(threads=1, memory_limit="950MB", temp_directory=tmp)
        ) as db,
    ):
        sha = sources(db)
        # The calendar comparison uses one build per day. Include the other
        # November 23 build, the one with saved predictions, as well.
        results = [compare(db, key, sha) for key in (*SNAPSHOTS, "b157a29")]
        results.sort(key=lambda r: (r["day"], r["snapshot"]))
        assert len({r["snapshot"] for r in results}) == 7
        latest = check(db, F / "dec11", sha)
        latest["snapshot"] = "909cb22"
        assert not (
            latest["earlier_terminal"] or latest["paused"] or latest["reopened"]
        )
        print(json.dumps([*results, latest], sort_keys=True, indent=2))
