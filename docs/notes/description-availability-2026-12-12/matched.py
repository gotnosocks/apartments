"""Contrast missing-copy cases with ordinary listings and their within-building peers."""

import argparse
import csv
import json
from pathlib import Path
import duckdb
import numpy as np
from inventory import HERE, DB, CACHE, BASE, OUT
from compare import load, metrics


def frame(c, run):
    info, s = load(run)
    assert info["diagnostics"]["passes"] and info["dataset"] == str(BASE)
    assert (
        info["dataset_observations_sha256"]
        == json.loads((BASE / "manifest.json").read_text())["rows_sha256"]
    )
    c.register(
        "scores", {"listing_id": s["listing"], "pos": np.arange(len(s["listing"]))}
    )
    c.sql(f"set temp_directory='{OUT}/spill'")
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp table ads as select listing_id,building,unit_id,open,carried_heldout as held,
           year(price_at) as yr, least(bedrooms,4) as beds,not description_known as sparse
           from '{BASE}/rows.parquet'""")
    x = c.sql(f"""with histories as (
           select distinct building,unit_id,true as prior from ads where not held)
        select pos,md5_number_lower(a.building)%2 as fold,
            dense_rank() over(order by a.building) as site,yr,beds,a.sparse,
            coalesce(prior,false) as repeat,
            coalesce(length(t.photos),0) as photos,a.open
        from ads a join scores using(listing_id)
        join '{CACHE}/fit.parquet' t using(listing_id)
        left join histories h using(building,unit_id)
        where held order by pos""").fetchnumpy()
    assert np.array_equal(x["pos"], np.arange(len(s["listing"])))
    assert np.array_equal(
        np.unique(x["site"], return_inverse=True)[1],
        np.unique(s["building"], return_inverse=True)[1],
    ) or len(set(zip(x["site"], s["building"]))) == len(np.unique(x["site"])) == len(
        np.unique(s["building"])
    )
    return x, s


def paired(c, x, s):
    y = s["y"] - s["pred"]
    c.register(
        "test",
        dict(
            **x,
            covered=((s["cdf"] >= 0.1) & (s["cdf"] <= 0.9)).astype(int),
            signed_error=y,
            absolute=abs(y),
        ),
    )
    c.sql("""create temp table cells as with strata as (
        select *,case when yr<2020 then 0 when yr<=2022 then 1 else 2 end era,
             photos>0 as illustrated from test where not open)
        select site,fold,beds,era,illustrated,repeat,sparse,count(*) n,
             avg(covered) cov,avg(signed_error) err,avg(absolute) mae from strata group by all""")
    results = []
    for k, cond in [
        ("all", "true"),
        ("even", "x.fold=0"),
        ("odd", "x.fold=1"),
        ("recent", "x.era=2"),
    ]:
        d = c.sql(f"""select x.site,x.n,y.n as controls,x.cov as sparse_cov,y.cov as other_cov,
                x.cov-y.cov as coverage,x.err-y.err as signed_error,x.mae-y.mae as absolute
                from cells x join cells y using(site,era,beds,repeat,illustrated)
                where x.sparse and not y.sparse and {cond} order by x.site""").fetchnumpy()
        sites, i = np.unique(d["site"], return_inverse=True)
        row = dict(
            group=k,
            matched=int(sum(d["n"])),
            others=int(sum(d["controls"])),
            buildings=len(sites),
        )
        weight = d["n"] / sum(d["n"])
        for metric in (
            "sparse_cov",
            "other_cov",
            "coverage",
            "signed_error",
            "absolute",
        ):
            delta = d[metric]
            row[metric] = avg = np.dot(delta, weight)
            b = np.bincount(i, weights=weight * (delta - avg))
            row[metric + "_se"] = np.sqrt(len(b) / (len(b) - 1) * np.dot(b, b))
        results.append(row)
    return results


def save(name, rows):
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(path):
    with duckdb.connect(config=DB) as c:
        x, s = frame(c, path)
        p = paired(c, x, s)
    save("matched.csv", p)
    print(p[0])
    rows = []
    closed = ~x["open"]
    for k, m in dict(
        all=closed,
        even=x["fold"] == 0,
        odd=x["fold"] == 1,
        early=x["yr"] < 2020,
        pandemic=(x["yr"] >= 2020) & (x["yr"] <= 2022),
        recent=x["yr"] > 2022,
        no_photo=x["photos"] == 0,
        photos=x["photos"] > 0,
        history=x["repeat"],
        new_unit=~x["repeat"],
        active=x["open"],
    ).items():
        for sparse in [True, False]:
            mask = (
                m & (x["sparse"] == sparse) & (x["open"] if k == "active" else closed)
            )
            n = int(sum(mask))
            r = dict(
                group=k,
                sparse=sparse,
                n=n,
                buildings=len(np.unique(x["site"][mask])),
                **metrics(s, mask),
            )
            r["mean_elpd"] = r["elpd"] / n
            rows.append(r)
            if sparse:
                print(k, n, round(r["coverage80"], 4), r["low"], r["high"])
    save("scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    main(p.parse_args().run)
