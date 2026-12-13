"""Build a small, offline editorial dataset from the frozen SCM listing panel."""

import json
from pathlib import Path
from math import exp

import duckdb

root = Path(__file__).resolve().parents[1]
out = root / "src/apartments/site/static/why-rent"
work = root / "data/model/scm"
db = duckdb.connect(config={"threads": 2, "memory_limit": "900MB"})
for view in ["panel", "events", "blend/predictions"]:
    db.execute(f"create view {view.split('/')[-1]} as from '{work}/{view}.parquet'")


def rows(sql):
    return db.execute(sql).fetchall()


story = {}
story["n"] = rows("select count(*) from panel")[0][0]
db.execute("""create view season as select *,year(day) yr from panel where
 year(day) between 2018 and 2026 and month(day) between 7 and 11 and beds between 0 and 3""")
story["areas"] = (
    rows("""select area,beds,yr,count(*),round(median(net)),round(quantile_cont(net,.25)),round(quantile_cont(net,.75))
from season group by 1,2,3 having count(*)>=20 order by 1,2,3""")
)
story["boroughs"] = (
    rows("""select boro,beds,yr,count(*),round(median(net)),round(quantile_cont(net,.25)),round(quantile_cont(net,.75))
from season group by 1,2,3 order by 1,2,3""")
)
story["months"] = rows("""select boro,strftime(day,'%Y-%m'),round(median(net)),count(*)
from panel where day between '2018-01-01' and '2026-11-30' and beds=1 group by 1,2 order by 1,2""")
story["map"] = (
    rows("""select round((lon+74.265)*1438.596491/7)*7 x,round((40.92-lat)*1895.581395/7)*7 y,
round(median(net)),count(*),mode(area order by area) from season where beds=1 and yr=2026
 group by 1,2 having count(*)>=5 order by 2,1""")
)
story["coast"] = json.loads((out.parent / "nyc-basemap.json").read_text())["coastlines"]
story["blocks"] = (
    rows("""select bid=6637508,round((avg(lon)+73.98534)*84000),round((avg(lat)-40.6969)*111000),
round(median(net)),count(*),median(floors) from season where area='brooklyn/Downtown Brooklyn'
and yr=2026 and beds=1 group by bid having count(*)>=8 order by 4""")
)
story["units"] = (
    rows("""select floor::int,round(net),sqft,day::varchar from panel where bid=6637508 and beds=1
and day between '2026-08-01' and '2026-09-30' and floor is not null order by 1,2""")
)
story["past"] = rows(
    """select day::varchar,round(net) from panel where bid=6637508 and uid=1164219 order by day"""
)
changes = rows("select prices from events where listing_id=5146664")[0][0]
story["sale"] = [
    [3 if i == 0 else int(a["changedAt"][8:10]), a["price"]]
    for i, a in enumerate(changes)
]
q = json.loads((work / "blend/calibration.json").read_text())["net"]["brooklyn_repeat"][
    "q"
]
mu, s, net, gross = rows(
    "select net_mu,net_scale,net,gross from predictions where listing_id=5146664"
)[0]
story["forecast"] = [round(exp(mu + s * q[i])) for i in (4, 12, 20)]
assert (
    round(net) == 3804
    and gross == 4150
    and story["sale"] == [[3, 4345], [9, 4300], [16, 4250], [29, 4150]]
)
assert len(story["months"]) == 321
(out / "data.js").write_text(
    "const DATA=" + json.dumps(story, separators=(",", ":")) + ";"
)
print(
    story["forecast"],
    story["n"],
    len(story["map"]),
    len(story["blocks"]),
    story["units"],
)
print([a for a in story["boroughs"] if a[1] == 1 and a[2] == 2026])
print([a for a in story["areas"] if "Downtown Brooklyn" in a[0] and a[1] == 1])
print(story["blocks"][:3], story["blocks"][-2:])
