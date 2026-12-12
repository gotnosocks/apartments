"""Reconcile the headline comparisons using only committed aggregates and Python."""

import csv
import json
from pathlib import Path

NOTES = Path(__file__).resolve().parent.parent
NEXT = "next-capture-2026-12-12"
SPLIT = "recovery-cutoff-2026-12-12"


def read(folder, name):
    return json.loads((NOTES / folder / f"{name}.json").read_text())


def rows(folder, name):
    with (NOTES / folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def samples():
    sources = read(NEXT, "changes")
    for side, folder in [("before", "protected-archive-2026-12-12"), ("after", NEXT)]:
        source = sources[side]["rows"]
        verified = read(folder, "verified")
        assert source["sha256"] == verified["inputs"]["old"]
        assert verified["unchanged"] == source["rows"] - verified["removed"]
        assert verified["rows"] == verified["unchanged"] + verified["added"]
        print(
            f"{source['rows']:,} − {verified['removed']:,} + {verified['added']:,} = {verified['rows']:,}"
        )
    screen = read(NEXT, "relink")
    assert screen["sample_sha256"] == verified["sha256"]
    members = read(SPLIT, "counts")["membership"]
    for extra in (False, True):
        (group,) = [g for g in screen["changes"] if g["extra"] == extra]
        total = group["retained"] + group["newly_flagged"]
        kind = "additions" if extra else "existing ads"
        print(f"December 12 history review  {total:,} {kind}")
        if extra:
            assert total == sum(g["flagged"] for g in members)
    for item in members:
        if item["extra"] and item["role"] == "train":
            print(
                f"Training additions  {item['n']:,} or {item['n'] - item['flagged']:,} under stricter review"
            )
        if item["role"] == "test":
            print(
                f"Frozen tests  {item['n'] - item['opened']:,} closed and {item['opened']:,} open"
            )
            assert all(
                g["screened"] == item["price_screen"]
                and not g["route_difference"]
                and not g["price_difference"]
                for g in read(SPLIT, "prices")["checks"]
            )
    lost = read(SPLIT, "shared")["lost"]
    for g in lost:
        kind = "open" if g["open"] else "closed"
        print(f"Targets losing their final prior  {g['loses_last']:,} {kind}")
    exposure = rows("ask-chronology-2026-12-12", "exposure")
    print(
        "Earlier timing study, training cuts and affected targets",
        sum(int(r["training_cut"]) for r in exposure),
        sum(int(r["affected"]) for r in exposure),
    )


def offers():
    old = read("exit-terms-2026-12-12", "monitor")
    new = read(NEXT, "refresh")
    assert old["ads_sha256"] == new["old"]["ads"]
    windows = [
        {
            g["status"]: (g["lost_offers"], g["stable_offers"])
            for g in old["groups"]
            if g["in_rows"] and g["consecutive"] and g["elapsed_days"] == "0-1"
        },
        {
            g["status"]: (g["lost"], g["eligible"])
            for g in new["offers"]
            if g["consecutive"] and g["close_dates"]
        },
    ]
    for day, window in zip(("dec11", "dec12"), windows, strict=True):
        terminal = [window[k] for k in ("RENTED", "DELISTED", "NO_LONGER_AVAILABLE")]
        print(
            day,
            "one-day losses / eligible, terminal",
            tuple(map(sum, zip(*terminal, strict=True))),
            "active",
            window["ACTIVE"],
        )
        sequence = read("offer-sequences-2026-12-12", day)["all_records"]
        verified = read("offer-sequences-2026-12-12", "verified")[day]
        for group, field in [("terminal", "losses"), ("active", "active_losses")]:
            m = sequence[group]
            assert (
                m["matched_pairs"] == verified[group]
                and m["matched_losses"] == verified[field]
            )
            print(
                day,
                group,
                "full history",
                m["matched_losses"],
                "/",
                m["matched_pairs"],
                "using only latest",
                m["matched_latest_losses"],
                "/",
                m["matched_latest"],
            )
    for g in read(NEXT, "stability"):
        if "previous" in g:
            assert (
                g["previous"] - g["removed"]
                == g["carried"]
                == g["observed"] - g["added"]
            )


def scores():
    for folder in ("archive-outliers-2026-12-11", "fractional-replication-2026-12-12"):
        groups = {r["group"]: r for r in rows(folder, "paired")}
        for group in ["primary", "closed"]:
            r = groups[group]
            gain, se = float(r["elpd_delta"]), float(r["se"])
            ratio = float(r["after_median_abs_log_error"]) / float(
                r["before_median_abs_log_error"]
            )
            print(
                folder,
                group,
                r["n"],
                f"{gain:+.2f} ± {se:.2f} nats ({gain / se:.3f} SE),",
                f"median absolute log error {ratio - 1:+.2%},",
                f"coverage {float(r['before_coverage80']):.2%} → {float(r['after_coverage80']):.2%}",
            )
    assert int(groups["edited_closed"]["n"]) + int(groups["other_closed"]["n"]) == int(
        groups["closed"]["n"]
    )


if __name__ == "__main__":
    samples()
    offers()
    scores()
