"""Query fitted rent scenarios or simulate a scored listing from the saved model."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .prepare import WORK
from .structural import SCENARIOS, Response, simulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).parent / "results"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=WORK / "blend"
        if (WORK / "blend" / "predictions.parquet").is_file()
        else WORK / "state",
    )
    parser.add_argument("--scenario", choices=list(SCENARIOS))
    parser.add_argument(
        "--bias",
        type=float,
        default=0.0,
        help="Unmeasured differential growth in log points per full dose",
    )
    parser.add_argument(
        "--dose",
        type=float,
        default=1.0,
        help="1 for a full contrast, -1 to reverse. Station dose is meters divided by 400.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--base", type=float, help="Hypothetical reference net ask in monthly dollars"
    )
    source.add_argument(
        "--listing",
        type=int,
        help="Scored listing ID from the July–December 2026 replay",
    )
    parser.add_argument(
        "--observed",
        action="store_true",
        help="Use the known price pair instead of sampling",
    )
    parser.add_argument("--set-opening", type=float)
    parser.add_argument("--pass-through", type=float)
    args = parser.parse_args()
    try:
        response = (
            Response.load(args.results, args.scenario, args.dose, args.bias)
            if args.scenario
            else None
        )
        if response is None and (args.dose != 1 or args.bias):
            parser.error("Dose and bias require a scenario")
        if args.base is not None:
            if (
                response is None
                or args.observed
                or args.set_opening is not None
                or args.pass_through is not None
            ):
                parser.error(
                    "--base requires --scenario. Opening interventions require --listing."
                )
            result = response.summary(args.base)
        else:
            row = pd.read_parquet(
                args.model / "predictions.parquet",
                filters=[("listing_id", "=", args.listing)],
            )
            cal, joint = [
                json.loads((args.model / (k + ".json")).read_text())
                for k in ("calibration", "joint")
            ]
            result = simulate(
                row,
                cal,
                joint,
                response,
                args.set_opening,
                args.pass_through,
                args.observed,
            )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
