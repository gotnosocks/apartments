"""Repeat the source-price audit with the first-ask training pool."""

from pathlib import Path
import sys

import duckdb
from check import FIRST, timing

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "peer-integrity-2026-12-12")
)
from replay import DB, inputs
from guard import endpoint


def verify(c):
    inputs(c)
    for k, source in (("reduced", timing.TRIAL), ("recovered", FIRST)):
        c.sql(f"""update kept set included=listing_id in
            (select listing_id from '{source}/rows.parquet')""")
        endpoint(c, k, "replication", mode="training")
    fields = ("chosen_before_page", "route_before_page", "latest_ask", "how")
    change = " or ".join(f"r.{k} is distinct from a.{k}" for k in fields)
    for result in c.sql(f"""select k.replication,count(*),countif({change}),
        countif(a.latest_ask is distinct from k.latest_ask),countif(a.how is distinct from k.latest_ask_how)
        from kept k join reduced r using(listing_id) join recovered a using(listing_id)
        semi join '{timing.TRIAL}/rows.parquet' t using(listing_id)
        group by k.replication order by 1""").fetchall():
        print(result)
        assert result[2:] == (0, 0, 0)


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        verify(c)
