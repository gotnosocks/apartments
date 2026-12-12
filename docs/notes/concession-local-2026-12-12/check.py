"""Run from the project root. Reads frozen files, writes aggregate results only."""

from pathlib import Path
import json
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path("/data1/apartments/pipeline/datasets")


def setup(db):
    sql = db.sql
    sql("set timezone='America/New_York'")
    for name, path in {
        "ads": DATA / "ads-890e28b70fe742ba.parquet",
        "fresh": DATA / "ads-06d8226c85ba9323.parquet",
        "newrows": DATA / "rows-e6deb79ae55ebdd2.parquet",
        "s": "output/protected/sample/sample.parquet",
        "roles": "output/cutoff/main/roles.parquet",
    }.items():
        db.read_parquet(str(path)).create_view(name)
    sql("""create temp table offers as
      select q.listing_id::varchar listing_id, l.consecutive and l.gap_days<=1 rapid,
        q.months,q.term,q.amount,q.status, l.later_id,
        (z.active_raw::json->>'$.pricing.netEffectiveRent')::double net,
        (z.active_raw::json->>'$.pricing.price')::double gross,
        to_timestamp(z.last_at)::date captured
      from 'output/exit/review.csv' q
      join 'output/exit/lost.csv' l using(listing_id,status)
      join 'output/active/archive.parquet' z using(listing_id,active_sha,last_sha)""")
    assert sql("""select count(*),count(distinct listing_id),countif(
      months>0 and term>months and net>0 and abs(gross*(1-months/term)-net)<=1)
      from offers""").fetchone() == (310, 310, 310)
    sql("""create temp table audited as
      select o.*,s.building,s.bedrooms,s.full_baths, a.off_day,
        s.latest_ask=o.gross and s.latest_gross=o.gross and a.status=o.status
        and a.response_id=o.later_id and o.captured=a.fetched::date as consistent
      from offers o join roles using(listing_id) join s using(listing_id)
      join ads a using(listing_id) where role='train'""")
    assert sql(
        "select count(*),countif(rapid),countif(consistent) from audited"
    ).fetchone() == (303, 100, 303)
    sql("""create temp table targets as
        select 11 cohort,s.listing_id,s.building,s.bedrooms,s.full_baths,
          s.page,s.unit_id,s.split_unit,s.label_unit,s.latest_ask actual,
          coalesce(s.months_free>0,false) discount
        from roles r join s using(listing_id) join ads a using(listing_id)
        where r.role='test' and r.open and a.status='ACTIVE' and a.fetched::date='2026-12-11'
        union all
        select 12,n.listing_id,n.building,n.bedrooms,n.full_baths,
          n.page,n.unit_id,n.split_unit,n.label_unit,n.latest_ask,coalesce(n.months_free>0,false)
        from fresh f join newrows n using(listing_id) anti join ads using(listing_id)
        anti join roles using(listing_id)
        where f.status='ACTIVE' and f.fetched::date='2026-12-12'
          and n.building in (select building from audited)""")
    assert sql(
        "select count(*)=count(distinct listing_id) and min(actual)>0 from targets"
    ).fetchone()[0]
    sql("""create temp table train as
        select s.listing_id,s.building,s.bedrooms,s.full_baths,s.page,s.unit_id,s.split_unit,
           s.label_unit,s.latest_ask price, o.net,o.rapid,date '2026-12-11'-a.off_day age
        from s join roles r using(listing_id) join ads a using(listing_id)
          left join audited o using(listing_id)
        where r.role='train' and not r.open and s.building in (select building from audited)
          and a.status in ('RENTED','DELISTED','NO_LONGER_AVAILABLE')
          and a.fetched::date < date '2026-12-11'
          and a.off_day between date '2026-12-11'-365 and date '2026-12-10'
          and a.off_day<=a.fetched::date and s.latest_ask>0""")
    assert not sql(
        "select count(*) from train join targets using(listing_id)"
    ).fetchone()[0]
    sql("""create temp table comps as
        select t.cohort,t.listing_id,t.building,t.actual,t.discount,
          a.listing_id prior_id,a.age,a.price,a.net,a.rapid
        from targets t join train a using(building,bedrooms,full_baths)
        where t.page<>a.page and t.split_unit<>a.split_unit and t.unit_id<>a.unit_id
          and t.label_unit<>a.label_unit""")
    assert sql("""select count(*)=count(distinct (listing_id,prior_id)) and
               bool_and(price>net) from comps""").fetchone()[0]


def summarize(rows):
    if not rows:
        return {"n": 0}
    buildings, y, baseline, restored, omitted = zip(*rows, strict=True)
    y = np.array(y)
    _, group = np.unique(buildings, return_inverse=True)
    counts = np.bincount(group)
    out = dict(n=len(y), buildings=len(counts), largest=int(counts.max()))
    for name, p in (
        ("baseline", baseline),
        ("restored", restored),
        ("omitted", omitted),
    ):
        err = np.array(p) - y
        delta = abs(err) - abs(np.array(baseline) - y)
        data = dict(
            mae=abs(err).mean(),
            median_absolute_error=np.median(abs(err)),
            mean_error=err.mean(),
            mean_abs_log_error=abs(np.log(p / y)).mean(),
        )
        if name != "baseline":
            sums = np.bincount(group, weights=delta)
            data.update(
                delta_mae=delta.mean(),
                improved=int((delta < -1e-6).sum()),
                equal_building_delta=(sums / counts).mean(),
                mean_price_shift=np.mean(np.subtract(p, baseline)),
            )
            if len(counts) > 1:
                loo = (sums.sum() - sums) / (len(y) - counts)
                rng = np.random.default_rng(20261212)
                draws = rng.integers(len(counts), size=(10000, len(counts)))
                boot = sums[draws].sum(1) / counts[draws].sum(1)
                data.update(
                    leave_one_building_out=[loo.min(), loo.max()],
                    building_bootstrap_95=list(np.quantile(boot, [0.025, 0.975])),
                )
        out[name] = data
    return out


def score(db, cohort, rapid, half):
    # Same predictors, sample and weights throughout. Only the treatment of the ask varies.
    rows = db.sql(f"""with source as (select *, net is not null and ({"rapid" if rapid else "true"}) changed,
            pow(2,-age/{half}) w from comps where cohort={cohort})
       select building, actual,
           exp(sum(w*ln(price) order by prior_id)/sum(w order by prior_id)) baseline,
           exp(sum(w*ln(if(changed,net,price)) order by prior_id)/sum(w order by prior_id)) restored,
           exp(sum(w*ln(price) order by prior_id) filter(not changed)/sum(w order by prior_id) filter(not changed)) omitted,
           discount,listing_id
       from source group by building,listing_id,actual,discount having bool_or(changed)
       order by listing_id""").fetchall()
    common = [r for r in rows if r[4] is not None]
    result = dict(
        exposed=len(rows),
        no_other_comp=len(rows) - len(common),
        common=summarize([r[:5] for r in common]),
    )
    for flag, name in [(True, "with_discount"), (False, "without_discount")]:
        result[name] = summarize([r[:5] for r in common if r[5] == flag])
    if rows:
        result["all_exposed_delta_mae"] = np.mean(
            [abs(r[3] - r[1]) - abs(r[2] - r[1]) for r in rows]
        )
    return result


def main():
    with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as db:
        setup(db)
        output = {
            "train_offers": db.sql(
                "select count(net),countif(rapid) from train"
            ).fetchone()
        }
        for cohort in (11, 12):
            output[f"targets_{cohort}"] = db.sql(
                f"""select count(*),count(distinct building) from targets where cohort={cohort}"""
            ).fetchone()
            output[f"used_offers_{cohort}"] = db.sql(
                f"""select count(distinct prior_id) filter(net is not null),count(distinct prior_id) filter(rapid) from comps where cohort={cohort}"""
            ).fetchone()
            for rapid in (True, False):
                for half in (90, 30, 180):
                    output[f"{cohort}_{'rapid' if rapid else 'all'}_{half}"] = score(
                        db, cohort, rapid, half
                    )
        (ROOT / "results.json").write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
