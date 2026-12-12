"""Freeze a December 11 test cohort and label training eligibility. No model features."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow.parquet as pq
from rentfrontier import b0data, splits

HERE = Path(__file__).resolve().parent
ROOT = Path("/data1/apartments")
TRIAL = ROOT / "tmp/quality-market-20261212"
BASE = ROOT / "tmp/market-followup-20261212/market/rows.parquet"
ADDITIONS = (
    TRIAL
    / "frontier/datasets/b0-4ad79c2e62a429b2-alldata-dense-nyc-market-bedtext-textflags-mbq/rows.parquet"
)
REG = ROOT / "external/registry/20261211-d43f2a3-extend/registry.parquet"
ORIGINAL = ROOT / "pipeline/datasets/rows-909cb2223723d2e6.parquet"
ARCHIVE = Path("output/protected/sample/sample.parquet")
REVIEW = Path("output/protected/review.csv")
KEYS = ("split_unit", "page", "unit_id", "label_unit")
DAY = "2026-12-11"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(db):
    protected = json.loads(
        (HERE.parent / "protected-archive-2026-12-12/verified.json").read_text()
    )
    metrics = json.loads(
        (HERE.parent / "market-replay-2026-12-12/verification.json").read_text()
    )
    queues = json.loads(
        (HERE.parent / "archive-quality-2026-12-12/artifacts.json").read_text()
    )
    pins = {
        BASE: "60df9afb5738dec746b26f8abb5fd8dbfb7b8ccdb0869a647b70574f07fc2e6f",
        ADDITIONS: metrics["mbq_filter"]["sha256"],
        REG: "875c634d9f5ad7e5e585b567f7cbc37d79e01c4eefda799e0cf85f4ab44af8d9",
        ORIGINAL: protected["inputs"]["old"],
        ARCHIVE: protected["sha256"],
        REVIEW: queues[str(REVIEW)]["sha256"],
    }
    for p, digest in pins.items():
        if sha(p) != digest:
            raise ValueError(f"unexpected input {p}")
    db.sql("set timezone='UTC'")
    for name, path in [
        ("source_rows", ORIGINAL),
        ("market", BASE),
        ("combined", ARCHIVE),
        ("candidate", ADDITIONS),
        ("registry", REG),
    ]:
        db.read_parquet(str(path)).create_view(name)
    db.read_csv(str(REVIEW), all_varchar=True).create_view("review")
    db.sql("""create temp table added as
           select listing_id from combined anti join source_rows using(listing_id)""")
    assert db.sql("select count(*) from added").fetchone() == (7640,)
    assert db.sql("""select count(*),count(distinct listing_id) from review
          where extra::bool and listing_id in (from added)""").fetchone() == (809, 809)
    assert (
        db.sql("""select count(*) from market m left join registry r using(building)
        where r.bbl is null or left(r.bbl,1) not in ('1','2','3','4','5')""").fetchone()
        == (0,)
    )
    db.sql("""create temp table membership as
        select m.listing_id,m.building,m.unit_id as fitted,m.price_at,m.latest_day,m.open,false as extra
        from market m join registry r using(building) semi join combined using(listing_id)
        where left(r.bbl,1) in ('1','3','4')
        union all
        select listing_id,building,unit_id,price_at,latest_day,open,true
        from candidate semi join added using(listing_id)""")
    assert db.sql("""select count(*)-count(distinct listing_id),countif(a.listing_id is null
        or m.fitted is distinct from a.split_unit or m.building is distinct from a.building
        or m.open is null or (not m.open and m.price_at is distinct from a.price_at)
        or m.latest_day is null or a.price_at is null)
        from membership m left join combined a using(listing_id)""").fetchone() == (
        0,
        0,
    )
    return {str(p): v for p, v in pins.items()}


def freeze(db, scratch):
    # Limit live DuckDB buffers during the pandas draw. Only the key columns enter it.
    keys = scratch / "keys.parquet"
    db.sql(f"""copy (select listing_id audit_id,building,fitted unit_id,price_at,open
        from membership where not extra order by listing_id) to '{keys}' (format parquet)""")
    frame = pq.read_table(keys).to_pandas()
    mask = splits.one_fit_split(frame)
    assert mask[frame.open].all()
    held = frame.loc[mask, ["audit_id"]].rename(columns={"audit_id": "listing_id"})
    db.register("selection", held)
    db.sql("create temp table held as from selection")
    db.unregister("selection")
    print("frozen", len(frame), len(held), flush=True)


def prices(db):
    # Each arm has a separate kept population. Use its own pinned pre-ledger
    # first ask, never a neighbor's price or the result of a peer comparison.
    for extra, root, market in [(False, ROOT, BASE), (True, TRIAL, ADDITIONS)]:
        state = root / "pipeline/state/pipeline.duckdb"
        m = json.loads(market.with_name("manifest.json").read_text())
        with (root / "pipeline/datasets/catalog.ndjson").open() as f:
            line = next(
                item
                for item in map(json.loads, f)
                if item["rows"]["sha256"] == m["build"]["rows"]["sha256"]
            )
        db.sql(f"attach '{state}' as pipeline (read_only)")
        try:
            tables = b0data.price_tables(db, line)
            assert tables == m["price_tables"]
            a = tables["analysis.latest_ask"]
            c = tables["analysis.latest_change"]
            # Before either peer choice, s2 reads live or first. When s2
            # is inactive, the page replacement in s3 is independent too.
            db.sql(f"""create temp table choices_{extra} as
               with s1 as (
                 select a.listing_id,a.first_ask,c.last,c.digit_page,c.page_price,
                        coalesce(c.live,a.first_ask) as starting
                 from {a} a join {c} c using(listing_id)
                 semi join (from membership where extra={extra}) m using(listing_id)),
               s3 as (
                 select *,case when last and page_price/starting<=2 and starting/page_price<=2
                      then page_price else starting end as chosen from s1)
               select listing_id,first_ask>0 and starting/first_ask between 0.5 and 2
                 and not coalesce(last and (digit_page/chosen between 9 and 11
                        or chosen/digit_page between 9 and 11),false) as simple from s3""")
        finally:
            db.sql("detach pipeline")
    db.sql("create temp view choices as from choices_false union all from choices_true")


def assign(db):
    db.sql("""create temp table deadlines as select a.listing_id,a.building,a.page,a.split_unit,
         a.unit_id,a.label_unit,a.price_at::date posted from combined a semi join held using(listing_id)""")
    for key in KEYS:
        db.sql(f"""create temp table bound_{key} as
            select a.listing_id,min(t.posted) as by_{key} from combined a
            join deadlines t using(building,{key}) group by 1""")
    joins = " ".join(f"left join bound_{k} using(listing_id)" for k in KEYS)
    db.sql(f"""create temp table flags as
        with joined as (
          select m.listing_id,m.extra,m.open,h.listing_id is not null as held,
             r.listing_id is not null as review, not c.simple as peer_screen,
             a.price_at::date as posted,m.latest_day,m.price_at::date market_day,
             by_split_unit,least(by_split_unit,by_page,by_unit_id,by_label_unit) as cutoff
          from membership m join combined a using(listing_id)
          left join held h using(listing_id) left join choices c using(listing_id)
          left join (from review where extra::bool) r using(listing_id) {joins}
        )
        select *,case when held then 'test' when open then 'extra_open'
           when latest_day<posted or latest_day>date '{DAY}' then 'date'
           when latest_day>=by_split_unit then 'timing'
           when latest_day>=cutoff then 'other_identity'
           when peer_screen then 'price_review'
           else 'train' end as role
        from joined""")
    assert db.sql("""select count(*)=count(distinct listing_id), countif(peer_screen is null
            or (held and extra) or (open and not (extra or held)) or (review and not extra)),
            count(*)=(select count(*) from membership) from flags""").fetchone() == (
        True,
        0,
        True,
    )


def summarize(db, dest, pins):
    db.sql(f"""copy (select listing_id,extra,open,review,peer_screen,role from flags
          order by listing_id) to '{dest}/roles.parquet' (format parquet, compression zstd)""")
    db.sql("""create temp table gains as
       with counts as (select building,fitted,countif(not extra) previous_n,
           countif(extra) gained,countif(extra and not review) strict_gained
           from flags join membership using(listing_id,extra,open) where role='train' group by all)
       select m.listing_id,m.building,m.open,coalesce(previous_n,0) previous_n,coalesce(gained,0) gained,
           coalesce(strict_gained,0) strict_gained
       from membership m semi join held using(listing_id) left join counts using(building,fitted)""")
    groups = []
    for key in ["gained", "strict_gained"]:
        groups += (
            db.sql(f"""with b as (select building,open,count(*) n,countif(previous_n=0) first_prior
           from gains where {key}>0 group by all)
           select '{key}' as variant,open,sum(n)::bigint ads,sum(first_prior)::bigint first_prior,
           count(*) buildings,max(n) largest from b group by open order by open""")
            .to_arrow_table()
            .to_pylist()
        )

    def records(sql):
        return db.sql(sql).to_arrow_table().to_pylist()

    report = dict(
        inputs=pins,
        roles=sha(dest / "roles.parquet"),
        exposure=groups,
        membership=records("""select extra,role,count(*) n,countif(review)::bigint flagged,
        countif(peer_screen)::bigint price_screen,countif(open)::bigint opened from flags group by all order by 1,2"""),
        dates=records("""select extra, countif(open)::bigint open_count,countif(open and posted<market_day)::bigint earlier_post,
             countif(not held and not open and latest_day>=by_split_unit)::bigint late
             from flags group by extra order by extra"""),
        test_ids=hashlib.sha256(
            "\n".join(
                db.sql("select listing_id from held order by 1").fetchnumpy()[
                    "listing_id"
                ]
            ).encode()
        ).hexdigest(),
    )
    (dest / "counts.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    print(groups, flush=True)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp).resolve()
        dest = scratch / "assignment"
        dest.mkdir()
        with duckdb.connect(
            config=dict(
                threads=2,
                memory_limit="1300MB",
                temp_directory=str(scratch / "spill"),
                preserve_insertion_order=False,
            )
        ) as db:
            pins = sources(db)
            freeze(db, scratch)
            prices(db)
            assign(db)
            summarize(db, dest, pins)
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination)
