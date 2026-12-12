"""Executable structural price equations conditional on a natural listing opportunity.

The empirical context, including how the listing would naturally be marketed,
is an exogenous draw. Price shocks need not be independent of this context.
Actions replace a structural exposure, never an arbitrary column of a predictor.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .joint import Revision

SCENARIOS = {
    "laundry": (
        "laundry",
        "main",
        "change",
        "In-building to in-unit report, stable repeat layout",
    ),
    "laundry_plain": (
        "laundry",
        "plain",
        "change",
        "Same change with no renovation language in either ad",
    ),
    "fee": (
        "policy",
        "main",
        "post",
        "Post-FARE differential, no prior no-fee mentions versus at least half",
    ),
    "fee_explicit": (
        "policy",
        "explicit",
        "post",
        "Post-FARE differential, explicit broker language versus frequent no-fee",
    ),
    "station": (
        "transit",
        "main",
        "post",
        "400 m station-distance gain at the Second Avenue opening",
    ),
    "station_trend": (
        "transit",
        "trend",
        "post",
        "Same 400 m gain allowing differential linear trends",
    ),
}


@dataclass(frozen=True)
class Response:
    """Log shifts and sampling intervals on fixed opportunities, with optional bias."""

    label: str
    opening: float
    net: float
    interval: tuple[float, float]
    dose: float
    bias: float

    @classmethod
    def load(
        cls, root: Path, name: str, dose: float = 1.0, bias: float = 0.0
    ) -> "Response":
        study, variant, term, label = SCENARIOS[name]
        if (
            not np.isfinite([dose, bias]).all()
            or abs(dose) > 1
            or (study != "transit" and dose not in (-1.0, 0.0, 1.0))
        ):
            raise ValueError(
                "Use a binary contrast or a station gain up to 400 meters (dose 1)"
            )
        result = json.loads((root / (study + ".json")).read_text())
        effects = result[variant]["terms"][term]["outcomes"]
        cluster = "large_tile" if study == "transit" else "area"
        ci = effects["net"][cluster]
        return cls(
            label,
            effects["y"]["beta"],
            effects["net"]["beta"],
            (ci["lo"], ci["hi"]),
            dose,
            bias,
        )

    def summary(self, base: float) -> dict:
        if base <= 0 or not np.isfinite(base):
            raise ValueError("Monthly dollars must be positive")
        net_shift = (self.net - self.bias) * self.dose
        change = float(np.expm1(net_shift))
        return {
            "scenario": self.label,
            "dose": self.dose,
            "unmeasured_log_difference": self.bias,
            "opening_pct": 100
            * float(np.expm1((self.opening - self.bias) * self.dose)),
            "net_pct": 100 * change,
            "net_sampling_interval_pct": sorted(
                100 * float(np.expm1((v - self.bias) * self.dose))
                for v in self.interval
            ),
            "base_net": base,
            "shifted_net": round(base * (1 + change), 2),
            "interpretation": "Fixed listing, constant log response, holding common market conditions fixed. Unverified identifying assumptions.",
        }


def intervene(
    opening: np.ndarray,
    net: np.ndarray,
    response: Response | None = None,
    set_opening: float | None = None,
    pass_through: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an intervention to the same natural shocks. Inputs and outputs are log prices.

    A forced opening price requires a user-specified elasticity of the later ask.
    No causal elasticity is inferred from the observational conditional price law.
    """
    if response is not None:
        opening = opening + (response.opening - response.bias) * response.dose
        net = net + (response.net - response.bias) * response.dose
    if set_opening is None:
        if pass_through is not None:
            raise ValueError("Specify an opening price for pass-through")
        return opening, net
    if (
        pass_through is None
        or not np.isfinite([set_opening, pass_through]).all()
        or set_opening <= 0
    ):
        raise ValueError(
            "Setting opening rent requires a positive price and an explicit, finite pass-through elasticity"
        )
    fixed = np.full_like(opening, np.log(set_opening), dtype=float)
    return fixed, net + pass_through * (fixed - opening)


def simulate(
    row: pd.DataFrame,
    cal: dict,
    joint: dict,
    response: Response | None = None,
    set_opening: float | None = None,
    pass_through: float | None = None,
    observed: bool = False,
    n: int = 50000,
    seed: int = 808,
) -> dict:
    """Abduct the natural outcome pair or sample it, act, and return paired predictions."""
    if len(row) != 1:
        raise ValueError("The listing must identify exactly one scored ad")
    if observed:
        natural = np.log(row.rent.to_numpy()), np.log(row.net.to_numpy())
    else:
        natural = Revision.from_row(row, cal, joint).sample(
            np.random.default_rng(seed), n
        )
    scenario = intervene(*natural, response, set_opening, pass_through)

    def summary(pair):
        return {
            k: np.round(np.quantile(np.exp(z), [0.1, 0.5, 0.9]), 2).tolist()
            for k, z in zip(["opening", "net"], pair, strict=True)
        }

    result = {
        "listing_id": int(row.listing_id.iloc[0]),
        "base": "observed" if observed else "predictive",
        "quantiles": [0.1, 0.5, 0.9],
        "natural": summary(natural),
        "scenario": summary(scenario),
        "median_net_change": round(
            float(np.median(np.exp(scenario[1]) - np.exp(natural[1]))), 2
        ),
    }
    if not observed:
        result["p_unchanged_natural"] = float(np.mean(natural[0] == natural[1]))
    if response:
        result["transported_contrast"] = response.summary(result["natural"]["net"][1])
        result["warning"] = (
            "Applying a historical group contrast to one ad assumes transportability and shared shocks. It is not an individual causal estimate."
        )
    if set_opening is not None:
        result["assumed_elasticity"] = pass_through
    return result
