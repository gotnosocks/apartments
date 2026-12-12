"""Test the proposed ledger in temporary tables. Run in the pipeline environment."""

import argparse
from pathlib import Path
import duckdb
from models.ledger.entries import COLUMNS, read
from models.analysis import label_units, history_splits

HERE = Path(__file__).resolve().parent
PROPOSALS = HERE / "2026-12-12-proposals.ndjson"
DATA = Path("/data1/apartments/pipeline/datasets")


def body(name):
    s = (Path("pipeline/models") / f"{name}.sql").read_text()
    return s[s.index("\nWITH ") :]


def status(c, extra):
    files = list(Path("pipeline/ledger").glob("*.ndjson"))
    proposals = [PROPOSALS, *extra]
    rows = read(proposals)
    assert len(read([PROPOSALS])) == 216
    assert len(read(files + proposals)) == len(read(files)) + len(rows)
    assert len({r["listing_id"] for r in rows}) == len(rows)
    assert all(
        r["change"] == "exclude" and r["when_keys"] == ["bedrooms", "period"]
        for r in rows
    )
    cols = ",".join(f"{k} {v}" for k, v in COLUMNS.items())
    c.sql(f"create temp table proposed ({cols})")
    c.executemany(
        "insert into proposed values (" + ",".join("?" for _ in COLUMNS) + ")",
        [[r[k] for k in COLUMNS] for r in rows],
    )
    assert c.sql(
        "select count(*) from ledger.entries semi join proposed using(listing_id)"
    ).fetchone() == (0,)
    query = body("ledger/status").replace("ledger.entries", "proposed")
    for tag, sha in [("archive", "909cb2223723d2e6"), ("fit", "46c28a792e87f72e")]:
        quotes = c.sql(f"""select count(*),countif(contains(t.txt,json_extract_string(e.evidence,'$[0].quote')))
        from proposed e join 'output/identity/{tag}.parquet' t using(listing_id)""").fetchone()
        assert quotes == (len(rows), len(rows)), quotes
        # Guards use only period and bedrooms. Validate on both exports then on pre-ledger rows.
        frozen = query.replace("analysis.kept", f"'{DATA}/rows-{sha}.parquet'")
        assert c.sql(
            f"select count(*) from ({frozen}) where status='live'"
        ).fetchone() == (len(rows),)
        print(tag, "exact original spans and live guards", quotes)
    c.sql("create temp table accepted as " + query)
    assert c.sql("select count(*) from accepted where status='live'").fetchone() == (
        len(rows),
    )
    c.sql("update proposed set when_bedrooms=when_bedrooms+1 where seq=1")
    assert c.sql(
        f"select count(*) from ({query}) where status='stale' and differs='bedrooms'"
    ).fetchone() == (1,)
    c.sql("update proposed set when_bedrooms=when_bedrooms-1 where seq=1")


class Local:
    def __init__(self, c):
        self.c = c

    def resolve_table(self, name):
        return {
            "analysis.ledger_rows": "source_rows",
            "analysis.label_units": "new_labels",
            "analysis.label_months": "new_months",
            "analysis.history_pairs": "pairs",
            "ads.placed": "placed",
        }[name]

    def var(self, name):
        assert name == "label_rule"
        return "unit-labels-v17"

    def fetchdf(self, sql):
        return self.c.sql(sql).df()


def rebuild(c, exclude, output):
    suffix = "anti join accepted using(listing_id)" if exclude else ""
    c.sql(
        f"create or replace temp table source_rows as select * from baseline {suffix}"
    )
    ctx = Local(c)
    for name, model in [("new_labels", label_units), ("new_splits", history_splits)]:
        df = next(model.execute(ctx, None, None, None), None)
        if df is None:
            cols = ",".join(f"{k} {v}" for k, v in model.COLUMNS.items())
            c.sql(f"create or replace temp table {name} ({cols})")
        else:
            c.register("computed", df)
            c.sql(f"create or replace temp table {name} as select * from computed")
            c.unregister("computed")
        if name == "new_labels":
            months = (
                body("analysis/label_months")
                .replace("analysis.label_units", "new_labels")
                .replace("analysis.ledger_rows", "source_rows")
            )
            c.sql("create or replace temp table new_months as " + months)
    select = (
        Path("pipeline/models/analysis/rows.sql").read_text().split("\nSELECT ", 1)[1]
    )
    for table in ("ledger_rows", "label_units", "label_months", "history_splits"):
        select = select.replace(
            "analysis." + table,
            ctx.resolve_table("analysis." + table)
            if table != "history_splits"
            else "new_splits",
        )
    c.sql("create or replace temp table trial as select " + select)
    diff = c.sql("""select countif(a.listing_id is null),countif(b.listing_id is null),
              countif(a.listing_id is not null and b.listing_id is not null and a.label_unit is distinct from b.label_unit),
              countif(a.listing_id is not null and b.listing_id is not null and a.split_unit is distinct from b.split_unit)
              from original a full join trial b using(listing_id)""").fetchone()
    print("excluding", exclude, "added removed relabeled repieced", diff)
    if exclude:
        c.sql("""create temp table retained as select a.listing_id, a.building,
              a.split_unit as before_piece,b.split_unit as after_piece
              from original a join trial b using(listing_id)""")
        transitions = c.sql("""with before_pairs as (
            select a.listing_id x, b.listing_id y from retained a join retained b using(building,before_piece)
            where a.listing_id<b.listing_id), after_pairs as (
            select a.listing_id x, b.listing_id y from retained a join retained b using(building,after_piece)
            where a.listing_id<b.listing_id)
            select countif(a.x is null),countif(b.x is null) from before_pairs a full join after_pairs b using(x,y)""").fetchone()
        print("surviving pairs gained, lost", transitions)
        if transitions != (0, 0) or diff[0] or diff[2]:
            print(
                "interacting proposals",
                c.sql("""with changed as (
                select coalesce(a.building, b.building) as building from original a
                full join trial b using(listing_id)
                where a.listing_id is null or (b.listing_id is not null and a.label_unit is distinct from b.label_unit)
                union
                select a.building from retained a join retained b using(building,before_piece)
                where a.after_piece is distinct from b.after_piece
                union
                select a.building from retained a join retained b using(building,after_piece)
                where a.before_piece is distinct from b.before_piece)
                select listing_id from original semi join accepted using(listing_id)
                semi join changed using(building) order by listing_id""").fetchall(),
            )
        assert transitions == (0, 0)
        n = c.sql("select count(*) from accepted").fetchone()[0]
        assert diff[:3] == (0, n, 0)
        assert (
            c.sql("""select count(*) from (
            select * exclude(split_unit) from trial except all select * exclude(split_unit) from original)""").fetchone()
            == (0,)
        )
        print(
            "affected groups",
            c.sql("""select count(distinct building),count(distinct before_piece),
            count(distinct after_piece) from retained where before_piece is distinct from after_piece""").fetchone(),
        )
        c.sql(f"""copy (select r.listing_id,count(distinct a.listing_id) as earlier_exclusions,
          count(distinct b.listing_id) as remaining_history
          from retained r join original t using(listing_id)
          left join (select * from original semi join accepted using(listing_id)) a
            on a.building=r.building and a.split_unit=r.before_piece and a.price_at<t.price_at
          left join trial b on b.building=r.building and b.split_unit=r.after_piece and b.price_at<t.price_at
          group by r.listing_id having count(distinct a.listing_id)>0 order by r.listing_id)
          to '{output}' (header)""")
    if not exclude:
        assert diff == (0, 0, 0, 0)
    else:
        assert c.sql(
            "select count(*) from trial semi join accepted using(listing_id)"
        ).fetchone() == (0,)
        assert c.sql(
            "select count(*) from original semi join accepted using(listing_id)"
        ).fetchone() == (n,)


def validate(path, extra=(), output="output/product/affected.csv"):
    with duckdb.connect(
        str(path), read_only=True, config=dict(threads=2, memory_limit="2200MB")
    ) as c:
        c.sql("set timezone='UTC'")
        assert c.sql("select count(*) from analysis.rows").fetchone() == (2867342,)
        status(c, extra)
        c.sql(
            "create temp table affected as select distinct building from analysis.rows semi join accepted using(listing_id)"
        )
        c.sql(
            "create temp table placed as select * from ads.placed semi join affected using(building)"
        )
        c.sql("""create temp table pairs as select unit_id,other_unit_id from analysis.history_pairs
             where unit_id in (select page_unit from placed) or other_unit_id in (select page_unit from placed)""")
        c.sql(
            "create temp table original as select * from analysis.rows semi join affected using(building)"
        )
        # Only exclusions, no overlap with any ledger action. Remove them at the same point as the live filter.
        c.sql(
            "create temp table baseline as select * from analysis.ledger_rows semi join affected using(building)"
        )
        print(
            "buildings, fit-ready",
            c.sql("select count(distinct building),count(*) from original").fetchone(),
        )
        rebuild(c, False, output)
        rebuild(c, True, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("--extra", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.extra and not args.output:
        p.error("--extra requires a separate --output")
    validate(args.snapshot, args.extra, args.output or "output/product/affected.csv")
