"""Score a corrected grouping on exactly the original cases and replay the site."""

import argparse
from pathlib import Path
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
import compare
import scales

OUT = Path("output/layout")
FIT = (
    compare.BASE.parent
    / "drift-building-phase-unitkn-ablate-b0-onefit-40b4f343-mbq-pieces-1212"
)


def main(step):
    if step == "scores":
        compare.main(OUT / "paired.csv", False, FIT, layout=True)
        scales.report(FIT)
    elif step == "ranking":
        import ranking

        ranking.main(
            OUT,
            seed=12262026,
            previous=[
                Path(__file__).resolve().parents[1]
                / "identity-quality-2026-12-11/ranking.csv"
            ],
        )
    else:
        import miss_read

        miss_read.merge(OUT)
        miss_read.report(OUT / "misses.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("scores", "ranking", "misses"))
    main(parser.parse_args().step)
