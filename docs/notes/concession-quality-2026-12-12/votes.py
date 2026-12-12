"""Validate the two independent reviews before joining the masked incentive sample."""

from collections import Counter
import csv
import json
from pathlib import Path
import duckdb

from extract import OUT


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def merge(dest, refined):
    votes = {}
    for i, reader in [(1, "claude" if refined else "google"), (2, "google")]:
        ids = [
            json.loads(line)["id"]
            for line in (dest / f"blind/terms-{i}.jsonl").read_text().splitlines()
        ]
        assert len(ids) == len(set(ids)) == 100 and not votes.keys() & set(ids)
        for ref in ids:
            votes[ref] = {"second_reader": reader}
        for name, col in [("openai", "first_vote"), (reader, "second_vote")]:
            data = read(dest / f"blind/{name}-{i}.csv")
            assert [r["id"] for r in data] == ids
            for r in data:
                # Some local reasons contain an unquoted comma. The first two
                # fields are atomic. Preserve the full explanation after them.
                if None in r:
                    r["reason"] = ",".join([r["reason"], *r.pop(None)])
                assert list(r) == ["id", "verdict", "reason"]
                r["verdict"] = r["verdict"].strip().lower()
                assert r["verdict"] in ("yes", "no", "unclear") and r["reason"].strip()
                votes[r["id"]][col] = r["verdict"]
    rows = [r | votes[r["id"]] for r in read(dest / "key.csv")]
    assert len({r["listing_id"] for r in rows}) == len(rows) == 200
    assert sum(int(r["positive"]) for r in rows) == 150
    with (dest / "votes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def report(rows):
    for expected in ("1", "0"):
        sample = [r for r in rows if r["positive"] == expected]
        print(expected, Counter((r["first_vote"], r["second_vote"]) for r in sample))
        if expected == "1":
            print(
                "not dual-supported",
                [
                    r["id"]
                    for r in sample
                    if r["first_vote"] != "yes" or r["second_vote"] != "yes"
                ],
            )


if __name__ == "__main__":
    import sys

    refined = "--refined" in sys.argv
    dest = OUT / "refined" if refined else OUT
    if "--merge" in sys.argv:
        report(merge(dest, refined))
        with duckdb.connect() as db:
            print(
                db.sql(f"""select count(*),sum(n),max(n),sum(bad),countif(bad>0),avg(1-bad/n)
                from (select building,count(*) n,countif(first_vote<>'yes' or second_vote<>'yes') bad
                    from read_csv('{dest}/votes.csv',all_varchar=true) join '{OUT}/archive-annual-1.parquet' using(listing_id)
                    where positive='1' group by building)""").fetchone()
            )
    else:
        report(
            read(Path(__file__).with_name("refined.csv" if refined else "votes.csv"))
        )
