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
    model = work / "blend"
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


def evidence() -> dict:
    """Expose only summary series to the interactive charts."""
    timings = load(HERE / "results" / "timing.json")
    calendar = load(HERE / "results" / "calendar_check.json")
    regimes = load(HERE / "results" / "regimes.json")
    rollout = load(HERE / "results" / "behavior_test.json")["rollout"]
    source = load(HERE / "results" / "opportunity.json")
    alternate = load(HERE / "results" / "balanced.json")
    final = load(HERE / "results" / "endpoint_test.json")
    opening = load(HERE / "results" / "chain_test.json")
    returns = {}
    for exposure in ("explicit", "broad"):
        for year in (2024, 2025, 2026):
            name = f"{exposure}_{year}"
            entry = source[name]
            for method, data in (
                ("adjusted", entry["augmented"]),
                ("balanced", alternate[name]),
                ("supported", alternate[name + "_supported"]),
            ):
                summary = {
                    "n": data.get("n", entry["baseline"]),
                    "seen": data.get("returned", entry["returned"]),
                }
                for key in (
                    "return",
                    "below_5pct",
                    "at_least_5pct",
                    "clipped",
                    "share_high_among_returns",
                ):
                    p = data[key]
                    summary[key] = [
                        round(v, 9)
                        for v in (
                            p["control"],
                            p["exposed"],
                            p["gap"],
                            p["area"]["lo"],
                            p["area"]["hi"],
                        )
                    ]
                if method == "adjusted":
                    summary.update(
                        extrapolated=data["all_return"]["gap"], **data["selection"]
                    )
                returns[name + "_" + method] = summary
    daily, fixed, bounds = {}, {}, {}
    for key, study in timings.items():
        fixed[key] = []
        for shift in range(-22, 23):
            week = calendar[key]["calendar"][str(shift)]
            fixed[key].append(
                [
                    week["capped"]["beta"],
                    *week["simultaneous"],
                    week["n"],
                    week["areas"],
                ]
            )
        bounds[key] = {}
        for horizon in (0, 7, 28):
            states = regimes[key]["both"][f"same_{horizon}"]
            bounds[key][str(horizon)] = [
                states["observed"],
                states["difference"],
                states["max_fraction"],
            ]
        path = study["path"]
        daily[key] = []
        for offset in range(-28, 15):
            v = path[str(offset)]
            day = v["delta1"]
            daily[key].append(
                [
                    *[round(day[k], 8) for k in ("beta", "lo", "hi")],
                    v["used"],
                    v["exposed25"],
                ]
            )
    return dict(
        daily=daily,
        fixed=fixed,
        bounds=bounds,
        returns=returns,
        odds=load(HERE / "results" / "odds.json"),
        chain=dict(
            supported=opening["supported"],
            baseline=opening["supported_baseline"],
            changes={
                key: {k: v["mean"] for k, v in row.items() if k != "components"}
                for key, row in opening["interventions"].items()
            },
        ),
        last=dict(
            baseline=final["supported_baseline"],
            changes={
                key: {k: v["mean"] for k, v in row.items() if k != "components"}
                for key, row in final["interventions"].items()
            },
        ),
        weekly={
            k: rollout[k]
            for k in (
                "supported",
                "baseline_supported",
                "effect",
                "start_gross_supported",
            )
        },
    )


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
        dict(examples=examples(work), effects=effects, **evidence()),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    path.write_text(
        left + "/* start data */\nconst DATA=" + data + ";\n/* end data */" + right
    )


def bundle(work: Path) -> Path:
    from .behavior import weights
    from .chain import hashes as first_day_hashes
    from .endpoint import frozen

    hashes = load(HERE / "results" / "blend_fit.json")["hashes"]
    for key, expected in hashes.items():
        if expected != fingerprint(work / key):
            raise ValueError(f"Price weights changed in {key}")
    hashes["trajectory"] = load(HERE / "results" / "trajectory_frozen.json")
    if hashes["trajectory"] != weights(work / "trajectory"):
        raise ValueError("Trajectory weights changed")
    hashes["endpoint"] = load(HERE / "results" / "endpoint_frozen.json")
    if hashes["endpoint"] != frozen(work / "endpoint"):
        raise ValueError("Final offer weights changed")
    if load(work / "endpoint" / "endpoint_dev.json") != load(
        HERE / "results" / "endpoint_dev.json"
    ):
        raise ValueError("Final offer selection changed")
    hashes["entry"] = load(HERE / "results" / "chain_frozen.json")
    if hashes["entry"] != first_day_hashes(work / "entry"):
        raise ValueError("First-day weights changed")
    for name in ("chain_dev.json", "chain_test.json"):
        if load(work / "entry" / name) != load(HERE / "results" / name):
            raise ValueError(f"Opening-to-exit result changed in {name}")
    index = load(HERE / "results" / "index_check.json")
    if index != load(work / "index_check.json"):
        raise ValueError("Inconsistent index validation")
    for key in ("state", "complete_peers"):
        if hashes[key]["reference.txt"] != hashes["trajectory"]["reference.txt"]:
            raise ValueError("The history index requires a single reference model")
    dest = work / "nyc-rent-scm.zip"
    manifest = {}
    with zipfile.ZipFile(
        dest.with_suffix(".partial"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as z:

        def add(p: Path, key: Path):
            if str(key) in manifest:
                raise ValueError(f"Duplicate file in bundle: {key}")
            z.write(p, str(key))
            with p.open("rb") as stream:
                manifest[str(key)] = hashlib.file_digest(stream, "sha256").hexdigest()
            return manifest[str(key)]

        files = [
            *HERE.glob("*.py"),
            *HERE.glob("*.md"),
            HERE / "report.html",
            HERE / "requirements.txt",
            HERE / "run",
            *HERE.glob("results/*.json"),
            *HERE.glob("tests/*.py"),
        ]
        for p in sorted(files):
            add(p, Path("rent_scm") / p.relative_to(HERE))
        for key, model in hashes.items():
            for member in [*model, "predictions.parquet"]:
                add(work / key / member, Path("data/model/scm") / key / member)
        for member, expected in sorted(index["index"].items()):
            if Path(member).name != member or member in (
                "contexts.parquet",
                "sequential.parquet",
            ):
                raise ValueError("Unexpected index member")
            if (
                add(work / "index" / member, Path("data/model/scm/index") / member)
                != expected
            ):
                raise ValueError(f"Saved index changed in {member}")
        scores = "policy_scores.parquet"
        policy_record = load(HERE / "results" / "policy_record.json")
        if add(work / scores, Path("data/model/scm") / scores) != policy_record[scores]:
            raise ValueError("Cross-fitted policy record changed")
        add(
            work / "endpoint" / "endpoint_dev.json",
            Path("data/model/scm/endpoint/endpoint_dev.json"),
        )
        add(
            work / "entry" / "chain_dev.json",
            Path("data/model/scm/entry/chain_dev.json"),
        )
        note = Path("docs/notes/asking-scm-2026-12-12.md")
        if note.is_file():
            add(note, note)
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in manifest.items()))
    dest.with_suffix(".partial").replace(dest)
    return dest


if __name__ == "__main__":
    report(WORK)
    print(bundle(WORK))
