"""Evaluate an advertised income ceiling separately from general stabilization language."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .blend import frame, mix
from .distribution import apply, metrics
from .evaluate import dump, fingerprint, load
from .precision import coordinates
from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify
from .train import DEV_START, TARGETS, TEST_END, TEST_START, TRAIN_END

# These rules concern advertised offer categories. They use no amounts, tenant
# attributes, demographic categories or inferences about individual eligibility.
PATTERN = (
    r"\b(?:income[ -]*(?:restrict|cap|limit|ceiling|eligib|based (?:housing|rent|apt|unit|program|apartment)|bracket|maximum)"
    r"|(?:max(?:imum)?\.?|upper) (?:allowable |permitted |gross |total |annual |combined |household |family )*income\b"
    r"|(?:income|earnings) (?:may not|cannot|can not|must not|not to|must be (?:below|under)) (?:exceed|be over|be above)?"
    r"|area median income|ami (?:unit|income|limit|bracket|band|apartment)"
    r"|(?:nyc )?housing (?:lottery|connect)|affordable housing (?:unit|program|lottery|eligib|initiative|application|apartment)"
    r"|hpd (?:special |affordable |household )?income|mitchell[ -]lama|inclusionary housing)"
)
NEGATIVE = r"\b(?:no|without|not an|not|not subject to|no maximum) (?:any )?(?:income[ -]*(?:restrict|cap|limit|ceiling|maximum)|maximum income)"


def identify(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return db.execute(
        """
        with a as (
            select listing_id,collected_at,response_id,
              lower(coalesce(raw_listing_json->>'$.description','')) as txt
            from r where listing_type='rental'
        ), flags as (
            select listing_id,collected_at,response_id,
                regexp_matches(txt,?) and not regexp_matches(txt,?) as program from a
        )
        select listing_id::bigint as listing_id
        from (select * from flags qualify row_number() over(
            partition by listing_id order by collected_at,response_id)=1)
        where program order by 1
    """,
        [PATTERN, NEGATIVE],
    ).df()


def extract(work: Path, root: Path) -> dict:
    source = manifest(root, SNAPSHOT)["records"]
    path = root / source["path"]
    verify(path, source["sha256"])
    with duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "850MB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp-program"),
        }
    ) as db:
        db.read_parquet(str(path)).create_view("r")
        marked = identify(db)
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.register("marked", marked)
        d = db.sql("""select p.listing_id,coalesce(p.regulated,false) as regulated,m.listing_id is not null as program
                from p left join marked m using(listing_id) where m.listing_id is not null or regulated""").df()
    if d.listing_id.duplicated().any():
        raise ValueError("Nonunique text information")
    d.to_parquet(work / "program.parquet", index=False)
    return dict(
        program=int(d.program.sum()),
        broad=int(d.regulated.sum()),
        both=int((d.program & d.regulated).sum()),
    )


def fit_residual(d: pd.DataFrame, t: str, cal: dict) -> dict:
    keys = d.gap.notna()
    separate = min(keys.sum(), (~keys).sum()) >= 40
    result = {}
    for name, g in (
        [("new", d[~keys]), ("repeat", d[keys])] if separate else [("all", d)]
    ):
        if len(g) < 2:
            result[name] = dict(n=len(g), offset=0.0, factor=1.0)
            continue
        pred = apply(g, t, cal)
        err = np.log(pred.actual / pred.mid)
        lo, med, hi = np.quantile(err / np.log(pred.hi80 / pred.lo80), [0.1, 0.5, 0.9])
        strength = len(g) / (len(g) + 30)
        factor = 1 + strength * (hi - lo - 1)
        result[name] = dict(
            n=len(g), offset=float(strength * med), factor=float(factor)
        )
    return result


def adjust(d: pd.DataFrame, t: str, cal: dict, spec: dict) -> pd.DataFrame:
    """Shift the median by a fraction of the log width and spread around it."""
    k, w = coordinates(d, t, cal)
    out = d.copy()
    s = d[t + "_scale"].to_numpy(dtype=float)
    offset = np.zeros(len(d))
    ratio = np.ones(len(d))
    for name, values in spec.items():
        if name == "all":
            mask = d.program.to_numpy(dtype=bool)
        else:
            mask = (d.program & (d.gap.notna() == (name == "repeat"))).to_numpy(
                dtype=bool
            )
        offset[mask] = values["offset"]
        ratio[mask] = values["factor"]
    out[t + "_mu"] = d[t + "_mu"] + offset * np.exp(w) + s * (1 - ratio) * k[:, 1]
    out[t + "_scale"] = ratio * s
    return out


def indicators(ads: Path | None) -> pd.Series:
    """Require a precomputed offer marker. Read no other fields from a live ad."""
    if ads is None:
        raise ValueError("Provide --ads with a boolean program column")
    import pyarrow.parquet as pq

    if "program" not in pq.read_schema(ads).names:
        raise ValueError("Provide --ads with a boolean program column")
    d = pd.read_parquet(ads, columns=["listing_id", "program"])
    if (
        not pd.api.types.is_bool_dtype(d.program)
        or d.program.isna().any()
        or d.listing_id.isna().any()
        or not d.listing_id.is_unique
    ):
        raise ValueError("One boolean program indicator required per listing ID")
    return d.set_index("listing_id").program


def alternative(
    d: pd.DataFrame, marked: pd.Series, cal: dict, spec: dict
) -> pd.DataFrame:
    """Return a separate opening marginal without modifying the original joint law."""
    flags = d.listing_id.map(marked)
    if len(flags) != len(marked) or not d.listing_id.is_unique or flags.isna().any():
        raise ValueError("Program indicators and predictions do not match")
    x = adjust(d.assign(program=flags), "rent", cal, spec)
    q, _ = coordinates(x, "rent", cal)
    out = d.copy()
    for j, level in enumerate((10, 50, 90)):
        out[f"rent_program_p{level}"] = np.exp(x.rent_mu + x.rent_scale * q[:, j])
    return out


def summarize(d: pd.DataFrame, t: str, cal: dict, spec: dict) -> dict:
    base = apply(d, t, cal)
    check = adjust(d.drop(columns=[t]), t, cal, spec)
    alt = apply(check.assign(**{t: d[t]}), t, cal)
    np.testing.assert_allclose(base[~d.program], alt[~d.program])
    sel = d.program
    tail = np.log(base.mid / base.actual).nlargest(len(base) // 100).index
    return dict(
        n=len(d),
        flagged=int(sel.sum()),
        program_buildings=int(d.loc[sel, "bid"].nunique()),
        most_overpriced_count=len(tail),
        most_overpriced_marked=int(sel.loc[tail].sum()),
        other_regulation=metrics(base[d.regulated & ~sel])
        if (d.regulated & ~sel).any()
        else None,
        before=metrics(base[sel]) if sel.any() else None,
        after=metrics(alt[sel]) if sel.any() else None,
        total_before=metrics(base),
        total_after=metrics(alt),
    )


def run(work: Path, root: Path, test: bool) -> dict:
    for key, lock in load(work / "blend_fit.json")["hashes"].items():
        if fingerprint(work / key) != lock:
            raise ValueError("Pricing weights changed")
    folder = work / "blend"
    cal = load(folder / "calibration.json")
    if not test:
        info = extract(work, root)
        print(info, flush=True)
        result = dict(count=info)
        d = mix(
            frame(work / "state", True),
            frame(work / "complete_peers", True),
            load(folder / "fit.json")["weight"],
        )
    else:
        d = frame(folder, False)
        result = load(work / "program_fit.json")
    traits = pd.read_parquet(work / "program.parquet")
    d = d.merge(traits, on="listing_id", how="left", validate="1:1")
    for k in ("program", "regulated"):
        d[k] = d[k].astype("boolean").fillna(False).astype(bool)
    for t in TARGETS:
        if test:
            obj = result[t]
            for name, g in (
                ("earlier_test", d[d.day < TEST_END]),
                ("december", d[d.day >= TEST_END]),
            ):
                if name == "december" and t == "net":
                    continue
                obj[name] = summarize(g, t, cal[t], obj["spec"])
        else:
            early = d[(d.day >= TRAIN_END) & (d.day < TEST_START)]
            if t == "net":
                early = early[early.end_day + pd.Timedelta(days=7) < TEST_START]
            spec = fit_residual(
                early[early.program & (early.day < DEV_START)], t, cal[t]
            )
            check = summarize(early[early.day >= DEV_START], t, cal[t], spec)
            a, b = check["before"], check["after"]
            good = bool(
                check["flagged"] >= 30
                and b["mdape"] < a["mdape"]
                and b["log_score"] > a["log_score"]
                and abs(b["cover80"] - 0.8) <= abs(a["cover80"] - 0.8)
            )
            obj = result[t] = dict(spec=spec, selected=good, development=check)
        print(t, obj["selected"], obj["spec"], flush=True)
    dump(work / ("program_audit.json" if test else "program_fit.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    run(args.work, args.root, args.test)
