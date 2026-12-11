"""Free follow-up from the miss read. Never use this analysis as a model input."""

import json
from pathlib import Path
import random

import duckdb
import numpy as np

from compare import FIT, load
from sample import DB


def crossfit(y, x, fold):
    """Compare with fold-specific mean. Leave every observation in one building together."""
    # Sufficient statistics for binary regression in all five training sets.
    key = fold * 2 + x
    n = np.bincount(key, minlength=10).reshape(5, 2)
    sums = np.bincount(key, weights=y, minlength=10).reshape(5, 2)
    nt = n.sum(axis=0) - n
    st = sums.sum(axis=0) - sums
    baseline = (st.sum(axis=1) / nt.sum(axis=1))[fold]
    prediction = (st / nt)[fold, x]
    return 1 - np.sum((y - prediction) ** 2) / np.sum((y - baseline) ** 2)


def main():
    result, scores = load(FIT)
    ds = Path(result["dataset"])
    inputs = json.loads((ds / "inputs.json").read_text())
    codes = inputs["rentfrontier.building_zones_kitchen_sink.CODES"]
    files = json.loads((ds / "manifest.json").read_text())["build"]
    path = files["records"]["path"]
    pool = sorted(set(scores["building"]))
    random.Random(20261211).shuffle(pool)
    unread = np.isin(scores["building"], pool[len(pool) // 2 :])
    with duckdb.connect(config=DB) as db:
        db.register(
            "unread",
            dict(listing_id=scores["listing"][unread], pos=np.flatnonzero(unread)),
        )
        db.sql(f"""create temp table latest as
            select listing_id::varchar as listing_id,
            arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) chosen
            from '{path}' semi join unread using(listing_id)
            where greatest(collected_at,last_collected_at) is not null group by listing_id""")
        rows = db.sql(rf"""with descriptions as (
            select r.listing_id::varchar as listing_id,json_extract_string(raw_listing_json,'$.description') txt
            from '{path}' r semi join latest l on r.listing_id=l.listing_id and r.response_id=l.chosen)
            select pos,
               coalesce(regexp_matches(txt,'(?i)\bloft\b'),false) and not coalesce(c."feat:LOFT",false) as unmarked_loft,
               coalesce(regexp_matches(txt,'(?i)\b(?:renovated|renovation|remodeled)\b'),false) as renovated
            from unread join '{ds}/rows.parquet' f using(listing_id)
            join '{files["rows"]["path"]}' a using(listing_id)
            left join descriptions d using(listing_id)
            left join '{codes}' c using(listing_id)
            where not f.open and not coalesce(f.income_restricted_v2,false)
                and not coalesce(f.shared_space_v2,false) and not coalesce(f.short_term,false)
                and not coalesce(f.bed_text_fewer,false) and not coalesce(f.bed_text_more,false)
                and coalesce(a.months_free,0)=0 order by pos""").fetchnumpy()
    idx = rows["pos"]
    assert len(idx) == len(np.unique(idx))
    groups, b = np.unique(scores["building"][idx], return_inverse=True)
    rng = np.random.default_rng(12112026)
    fold = rng.permutation(np.arange(len(groups)) % 5)[b]
    residual = (scores["y"] - scores["pred"])[idx]
    cdf = scores["cdf"][idx]
    print("Unread eligible", len(idx), "buildings", len(groups))
    for name in ("unmarked_loft", "renovated"):
        x = rows[name].astype(int)
        print(
            name,
            "hits",
            x.sum(),
            "low, middle, high",
            [
                (int(x[m].sum()), int(m.sum()))
                for m in (cdf < 0.01, (cdf >= 0.25) & (cdf <= 0.75), cdf > 0.99)
            ],
        )
        for label, y in (("signed", residual), ("absolute", abs(residual))):
            score = crossfit(y, x, fold)
            null = [crossfit(y, rng.permutation(x), fold) for _ in range(199)]
            print(label, "explained", score, "shuffled95", np.quantile(null, 0.95))


if __name__ == "__main__":
    main()
