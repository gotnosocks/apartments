"""Prespecified within-building contrasts on closed ads, clustered by building."""

import csv
import sys
from pathlib import Path

import duckdb
import numpy as np
from inventory import DB, OUT

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from snapshot import BASE
from compare import load

HERE = Path(__file__).resolve().parent


def controls(c):
    info, s = load(BASE)
    assert info["diagnostics"]["passes"]
    c.register(
        "scores", dict(listing_id=s["listing"], gap=s["y"] - s["pred"], cdf=s["cdf"])
    )
    c.sql(f"""create temp table observations as
      select s.listing_id,m.building,md5_number_lower(m.building)%2 as fold,
          m.bedrooms,case when year(m.price_at)<2020 then 0 when year(m.price_at)<2023 then 1 else 2 end era,
          coalesce(nullif(l.route,'unresolved'),'unmarked') route, gap, abs(gap) abs_gap,
          (cdf<.01 or cdf>.99)::int extreme
      from scores s join '{info["dataset"]}/rows.parquet' m using(listing_id)
      left join read_csv('{OUT}/fit-[01].csv',types={{'listing_id':'varchar'}}) l using(listing_id)
      where not m.open""")
    assert c.sql(
        "select count(*),count(distinct listing_id) from observations"
    ).fetchone() == (216339, 216339)
    c.sql("""create temp table cells as
       select building,fold,bedrooms,era,route,count(*) n,
              avg(gap) gap,avg(abs_gap) abs_gap,avg(extreme) extreme
       from observations group by all""")


def compare(c, route, fold):
    subset = "true" if fold == "all" else f"fold={fold}"
    n, raw, extreme = c.sql(f"""select count(*),avg(gap),avg(extreme)
         from observations where route='{route}' and {subset}""").fetchone()
    g = c.sql(f"""select building,sum(m.n) w,
           sum(m.n*(m.gap-u.gap)) signed_diff,
           sum(m.n*(m.abs_gap-u.abs_gap)) abs_diff,
           sum(m.n*(m.extreme-u.extreme)) tail_diff
           from cells m join cells u using(building,fold,bedrooms,era)
           where m.route='{route}' and u.route='unmarked' and {subset}
           group by building""").fetchnumpy()
    weight = np.asarray(g["w"], float)
    groups = len(weight)
    assert groups >= 2
    out = dict(
        route=route,
        fold=fold,
        marked=n,
        raw_mean=raw,
        raw_extreme=extreme,
        matched=int(weight.sum()),
        buildings=groups,
    )
    for key in ("signed_diff", "abs_diff", "tail_diff"):
        total = np.asarray(g[key], float)
        mean = total.sum() / weight.sum()
        u = (total - weight * mean) / weight.sum()
        out[key] = mean
        out[key + "_se"] = np.sqrt(np.dot(u, u) * groups / (groups - 1))
    return out


def study():
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        controls(c)
        rows = [
            compare(c, route, fold)
            for route in ("power", "heat", "separate")
            for fold in ("all", 0, 1)
        ]
    with (HERE / "contrasts.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["route"],
            r["fold"],
            r["marked"],
            r["matched"],
            r["buildings"],
            round(r["signed_diff"], 5),
            round(r["signed_diff_se"], 5),
        )


if __name__ == "__main__":
    study()
