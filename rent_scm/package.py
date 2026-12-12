"""Build a portable offline model bundle and populate the self-contained evidence report."""

import hashlib
import json
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from .distribution import apply
from .evaluate import fingerprint, load
from .joint import common
from .prepare import WORK
from .structural import SCENARIOS, Response
from .train import TEST_END

HERE = Path(__file__).resolve().parent


def examples(work: Path) -> list:
    """Pick one ad at the median predicted net price, blind to its actual price and error."""
    model = work / "state"
    cal = load(model / "calibration.json")
    joint = load(model / "joint.json")
    d = pd.read_parquet(model / "predictions.parquet")
    db = duckdb.connect(config={"threads": 3})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    areas = db.execute(
        "select listing_id,area from p where day>=? and day<?", ["2026-07-01", TEST_END]
    ).df()
    d = d[d.day < TEST_END].merge(areas, on="listing_id", validate="1:1")
    d["area"] = d.area.str.split("/", n=1).str[-1]
    for target in ("net", "rent"):
        v = apply(d, target, cal[target])
        for k in ["mid", "lo80", "hi80"]:
            d[target + k] = v[k]
    d.sort_values(["netmid", "listing_id"], inplace=True)
    groups = d.groupby(["boro", "area", "beds"], sort=True)
    d["n"] = groups.listing_id.transform("size")
    d["coverage"] = d.net.between(d.netlo80, d.nethi80)
    d["err"] = (d.netmid / d.net - 1).abs()
    d["group_error"] = groups.err.transform("median")
    d["group_coverage"] = groups.coverage.transform("mean")
    selected = (
        d[(d.n >= 20) & (groups.cumcount() == d.n // 2)]
        .sort_values(["boro", "area", "beds"])
        .copy()
    )
    selected["stay"] = common(selected, cal, joint["offset"])[4]
    return [
        [
            r.boro,
            r.area,
            r.beds,
            r.n,
            r.listing_id,
            str(r.day.date()),
            int(pd.notna(r.gap)),
            *[
                round(t)
                for t in [
                    r.netlo80,
                    r.netmid,
                    r.nethi80,
                    r.net,
                    r.rentlo80,
                    r.rentmid,
                    r.renthi80,
                    r.rent,
                ]
            ],
            *[round(100 * t, 2) for t in [r.stay, r.group_error, r.group_coverage]],
        ]
        for r in selected.itertuples()
    ]


def report(work: Path) -> None:
    path = HERE / "report.html"
    raw = path.read_text()
    left = raw.split("/* start data */")[0]
    right = raw.split("/* end data */")[-1]
    if left == raw or right == raw:
        raise ValueError("Missing report data markers")
    effects = {}
    for name in SCENARIOS:
        r = Response.load(HERE / "results", name)
        effects[name] = [r.opening, r.net, *r.interval]
    data = json.dumps(
        dict(examples=examples(work), effects=effects),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    path.write_text(
        left + "/* start data */\nconst DATA=" + data + ";\n/* end data */" + right
    )


def bundle(work: Path) -> Path:
    model = work / "state"
    hashes = load(HERE / "results" / "validation.json")["state"]["hashes"]
    if hashes != fingerprint(model):
        raise ValueError("Frozen files do not match the selected model")
    dest = work / "nyc-rent-scm.zip"
    manifest = {}
    with zipfile.ZipFile(
        dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        files = [
            *HERE.glob("*.py"),
            *HERE.glob("*.md"),
            HERE / "report.html",
            HERE / "requirements.txt",
            *HERE.glob("results/*.json"),
            *HERE.glob("tests/*.py"),
        ]
        for p in sorted(
            files + [model / name for name in [*hashes, "predictions.parquet"]]
        ):
            key = (
                str(Path("rent_scm") / p.relative_to(HERE))
                if p in files
                else str(Path("data/model/scm/state") / p.name)
            )
            z.write(p, key)
            manifest[key] = hashlib.sha256(p.read_bytes()).hexdigest()
        note = Path("docs/notes/asking-scm-2026-12-12.md")
        if note.is_file():
            z.write(note, str(note))
            manifest[str(note)] = hashlib.sha256(note.read_bytes()).hexdigest()
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in manifest.items()))
    return dest


if __name__ == "__main__":
    report(WORK)
    print(bundle(WORK))
