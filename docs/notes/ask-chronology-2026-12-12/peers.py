"""Can omitted ads' first asks alter another retained target? Compare both training pools."""

from pathlib import Path
import sys

import duckdb
from census import SAFE

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "peer-integrity-2026-12-12")
)
from replay import DB, inputs
from guard import endpoint

TRIAL = SAFE.parent / "b0-46c28a792e87f72e-mbq-clock-split-1212"


def pools(c):
    inputs(c)
    for name, path in (("control", SAFE), ("filtered", TRIAL)):
        c.sql(
            f"""update kept set included=listing_id in (select listing_id from '{path}/rows.parquet')"""
        )
        endpoint(c, name, "replication", mode="training")
    # Ignore subjects subsequently removed. Check the earlier and final choice.
    diff = " or ".join(
        f"a.{field} is distinct from b.{field}"
        for field in ("chosen_before_page", "route_before_page", "latest_ask", "how")
    )
    print(
        c.sql(f"""select k.replication,count(*),
               countif({diff}) changed,
               countif(b.latest_ask is distinct from k.latest_ask) price_diffs,
               countif(b.how is distinct from k.latest_ask_how) route_diffs
        from kept k join control a using(listing_id) join filtered b using(listing_id)
        where k.included group by k.replication""").fetchall()
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        pools(c)
