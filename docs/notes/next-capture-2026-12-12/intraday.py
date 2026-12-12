"""Measure closures after a source snapshot on its calendar day. Aggregate evidence only."""

from collections import Counter
from datetime import date, datetime
import json
import math
from pathlib import Path
import tempfile

import duckdb
import pyarrow.parquet as pq
from rentfrontier import market_outcomes as mo

STORE = Path("/data1/apartments")
D = STORE / "tmp/market-followup-20261212"
F = D / "fresh"
DEC5 = STORE / "frontier/datasets/b0-46c28a792e87f72e-alldata-dense-nyc-market"


def reason(row, day, built):
    strict = mo.classify(row, day)
    if strict not in ("observed", "unconfirmed_exit"):
        return strict
    if not row["prior_at"] < built < row["later_at"]:
        return "capture_order"
    end = row["off_day"]
    if (
        end is None
        or end < day
        or end > datetime.fromtimestamp(row["later_at"], mo.NY).date()
    ):
        return "outside_dates"
    if not row["final_day"] or not row["first_day"] <= row["final_day"] <= end:
        return "ask_outside_episode"
    ask = row["ask"]
    if ask is None or not math.isfinite(ask) or ask <= 0:
        return "invalid_ask"
    check = mo.history_reason(row)
    if check != "observed":
        return check
    # The main checker has ruled out conflicting ties, partial histories,
    # intermediate observed exits, multiple spells and inconsistent dates.
    events = sorted(
        (datetime.fromisoformat(e["changedAt"]).timestamp(), e["status"])
        for e in json.loads(row["changes"])
    )
    active = next(at for at, status in events if status == "ACTIVE")
    if active > row["prior_at"]:
        return "active_after_capture"
    latest = max((at, status) for at, status in events if at <= row["prior_at"])
    if latest[1] != "ACTIVE":
        return "not_active_at_capture"
    exit_at = next(
        at
        for at, status in events
        if at > active and status not in {"ACTIVE", "IN_CONTRACT"}
    )
    if (
        datetime.fromtimestamp(exit_at, mo.NY).date() != end
        or exit_at > row["later_at"]
    ):
        return "exit_mismatch"
    if exit_at <= built:
        return "exit_before_cutoff"
    return "same_day" if end == day else "later_day"


def replay(before, after, out):
    snapshot = json.loads((out / "manifest.json").read_text())
    expected = out / "outcomes.parquet"
    assert mo.sha256(expected) == snapshot["outcomes_sha256"]
    original = {r["listing_id"]: r for r in pq.read_table(expected).to_pylist()}
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=1,
                memory_limit="1250MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        a = mo.registered(db, before, "earlier")
        b = mo.registered(db, after, "later")
        cutoff = datetime.fromisoformat(a["built"])
        day = date.fromisoformat(snapshot["scoring_day"])
        assert cutoff.utcoffset() is not None and cutoff.astimezone(mo.NY).date() == day
        assert (
            a["rows_sha256"] == snapshot["earlier_rows"]
            and b["rows_sha256"] == snapshot["later_rows"]
        )
        records = Path(b["build"]["records"]["path"])
        assert (
            mo.sha256(records) == snapshot["records"] == b["build"]["records"]["sha256"]
        )
        rows = mo.capture_evidence(db, records, snapshot["open"])
        previous = dict(
            db.sql("select listing_id,latest_ask from earlier where open").fetchall()
        )
    counts = Counter()
    group = Counter()
    admitted = {}
    for r in rows:
        k = r["listing_id"]
        original_reason = mo.classify(r, day)
        assert original_reason == original[k]["reason"]
        if original_reason == "observed":
            assert (r["ask"], r["off_day"]) == (
                original[k]["followup_ask"],
                original[k]["off_day"],
            )
        if original_reason not in ("observed", "unconfirmed_exit"):
            continue
        key = reason(r, day, cutoff.timestamp())
        counts[original_reason + "/" + key] += 1
        if key in ("same_day", "later_day"):
            admitted[k] = (r["ask"], r["off_day"])
            direction = (
                "up"
                if r["ask"] > previous[k]
                else "down"
                if r["ask"] < previous[k]
                else "flat"
            )
            group[key + "/" + direction] += 1
    return dict(
        utc_cutoff=a["built"],
        strict_sha256=snapshot["outcomes_sha256"],
        reasons=dict(counts),
        prices=dict(group),
        supported=len(admitted),
    ), admitted


def main():
    result = {}
    result["dec5_to_11"], first = replay(DEC5, D / "market", D / "y-46c28a7")
    result["dec5_to_12"], second = replay(DEC5, F / "market", F / "dec05")
    result["dec11_to_12"], _ = replay(D / "market", F / "market", F / "dec11")
    result["dec5_revision"] = dict(
        added=len(second.keys() - first.keys()),
        removed=len(first.keys() - second.keys()),
        revised=sum(first[k] != second[k] for k in first.keys() & second.keys()),
    )
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
