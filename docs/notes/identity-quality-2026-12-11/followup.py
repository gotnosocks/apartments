"""Test phrases from a blind read on other buildings. Exploratory residual checks only."""

from pathlib import Path
import csv
import json

import duckdb
import numpy as np

from compare import FIT, load
from snapshot import DB, OUT, setup

PHRASES = {
    "dishwasher": r"\bdish[ -]?washer[s]?\b",
    "hardwood": r"\bhard[ -]?wood\b",
    "high_ceilings": r"\b(?:high|soaring|tall|lofty) ceilings?\b",
    "luxury": r"\bluxur(?:y|ious)\b",
    "no_fee": r"\bno[ -]+(?:broker[s’'' ]*[ -]*)?fees?\b",
    "renovated": r"\b(?:renovated|renovation|remodeled)\b",
}


def eligible(path, terms=PHRASES):
    result, scores = load(path)
    ds = Path(result["dataset"])
    source = json.loads((ds / "manifest.json").read_text())["build"]["rows"]["path"]
    features = ", ".join(
        f"coalesce(regexp_matches(lower(t.txt),'{pattern.replace(chr(39), chr(39) * 2)}'),false) as {name}"
        for name, pattern in terms.items()
    )
    with duckdb.connect(config=DB) as c:
        setup(c)
        c.register(
            "held",
            {"listing_id": scores["listing"], "pos": np.arange(len(scores["listing"]))},
        )
        x = c.sql(f"""select h.pos,{features} from held h
            join '{ds}/rows.parquet' f using(listing_id) join '{source}' r using(listing_id)
            join '{OUT}/fit.parquet' t using(listing_id)
            where md5_number_lower(f.building)%2=1 and not f.open and not coalesce(f.income_restricted_v2,false)
               and not coalesce(f.shared_space_v2,false) and not coalesce(f.short_term,false)
               and not coalesce(f.bed_text_fewer,false) and not coalesce(f.bed_text_more,false)
               and coalesce(r.months_free,0)=0 order by h.pos""").fetchnumpy()
    idx = x.pop("pos")
    assert len(idx) == len(np.unique(idx))
    keys, building = np.unique(scores["building"][idx], return_inverse=True)
    print(len(idx), "eligible ads in", len(keys), "other buildings")
    return x, building, scores["cdf"][idx], (scores["y"] - scores["pred"])[idx]


def contrast(y, x, building, fold):
    # Difference of two means. Sum influence functions by building before squaring.
    n = np.bincount(x)
    means = np.bincount(x, weights=y) / n
    influence = (y - means[x]) * (2 * x - 1) / n[x]
    group = np.bincount(building, weights=influence)
    se = np.sqrt(np.dot(group, group) * len(group) / (len(group) - 1))
    count = np.bincount(fold * 2 + x, minlength=10).reshape(5, 2)
    sums = np.bincount(fold * 2 + x, weights=y, minlength=10).reshape(5, 2)
    train_n, train_s = n - count, sums.sum(axis=0) - sums
    base = (train_s.sum(axis=1) / train_n.sum(axis=1))[fold]
    pred = (train_s / train_n)[fold, x]
    rsq = 1 - np.sum((y - pred) ** 2) / np.sum((y - base) ** 2)
    return means[1] - means[0], se, rsq


def report(path, out, terms=PHRASES):
    x, building, cdf, e = eligible(path, terms)
    fold = np.random.default_rng(20261212).permutation(
        np.arange(building.max() + 1) % 5
    )[building]
    rows = []
    for name, col in x.items():
        flag = col.astype(int)
        row = dict(trait=name, hits=int(flag.sum()), n=len(e))
        for group, m in [
            ("low", cdf < 0.01),
            ("control", (cdf >= 0.25) & (cdf <= 0.75)),
            ("high", cdf > 0.99),
        ]:
            row[group] = int(flag[m].sum())
            row[group + "_n"] = int(m.sum())
        for outcome, y in (("signed", e), ("absolute", abs(e))):
            effect, se, rsq = contrast(y, flag, building, fold)
            row[outcome] = effect
            row[outcome + "_se"] = se
            row[outcome + "_r2"] = rsq
        rows.append(row)
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    report(FIT, OUT / "followup.csv")
