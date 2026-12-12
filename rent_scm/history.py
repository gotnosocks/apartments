"""Online price measurements. An ad can enter another ad's history only after its event day."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

ORIGIN = np.datetime64("2010-01-01")
NEVER = 30000
STRIDE = 65536


def days(date: str) -> int:
    return int((np.datetime64(date) - ORIGIN).astype(int))


def number(frame: pd.DataFrame, key: str) -> np.ndarray:
    return frame[key].to_numpy(dtype=np.float32, na_value=np.nan)


def dates(frame: pd.DataFrame, key: str) -> np.ndarray:
    d = frame[key].to_numpy(dtype="datetime64[D]")
    return np.where(np.isnat(d), NEVER, (d - ORIGIN).astype(int)).astype(np.int32)


def closed(f: pd.DataFrame) -> np.ndarray:
    """Delay the latest ask until after the listing closes and the pipeline's stale window."""
    return dates(f, "end_day") + 7


def lag(value: np.ndarray, index: np.ndarray) -> np.ndarray:
    return np.where(index >= 0, value[index], np.nan).astype(np.float32)


@dataclass
class Past:
    """Group-wise event-time range queries with same-day ties strictly excluded."""

    order: np.ndarray
    keys: np.ndarray
    query: np.ndarray
    stop: np.ndarray

    @classmethod
    def make(cls, group: np.ndarray, event: np.ndarray, when: np.ndarray) -> "Past":
        if min(event.min(), when.min()) < 0 or max(event.max(), when.max()) >= STRIDE:
            raise ValueError("Event date outside the index calendar")
        base = pd.factorize(group)[0].astype(np.int64) * STRIDE
        key = base + event
        order = np.argsort(key, kind="stable")
        keys = key[order]
        query = base + when
        return cls(order, keys, query, np.searchsorted(keys, query))

    def bounds(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 < window < STRIDE:
            raise ValueError("Invalid window")
        return np.searchsorted(
            self.keys, np.maximum(self.query - window, self.query // STRIDE * STRIDE)
        ), self.stop

    def last(self, k: int = 1) -> np.ndarray:
        if k < 1:
            raise ValueError("The current row cannot be a lag")
        pos = self.stop - k
        hit = (pos >= 0) & (
            self.keys[pos.clip(min=0)] // STRIDE == self.query // STRIDE
        )
        return np.where(hit, self.order[pos.clip(min=0)], -1)

    def means(
        self, value: np.ndarray, windows: tuple[int, ...]
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        if not np.isfinite(value).all():
            raise ValueError("History values must be finite")
        cum = np.empty(len(value) + 1)
        cum[0] = 0.0
        # Reset the accumulator at every group boundary. A single global
        # prefix sum cancels algebraically but can transmit roundoff from
        # unrelated later events into a variance (and thus a tree split).
        ordered = pd.Series(value[self.order], dtype=np.float64)
        cum[1:] = ordered.groupby(self.keys // STRIDE, sort=False).cumsum().to_numpy()
        results = {}
        for window in windows:
            low, hi = self.bounds(window)
            count = hi - low
            subtract = (low > 0) & (
                self.keys[np.maximum(low - 1, 0)] // STRIDE == self.query // STRIDE
            )
            mean = (cum[hi] - np.where(subtract, cum[low], 0.0)) / np.maximum(count, 1)
            mean[count == 0] = np.nan
            results[window] = (mean.astype(np.float32), count.astype(np.float32))
        return results


def physical(f: pd.DataFrame, detail: bool) -> dict[str, np.ndarray]:
    """A small allowlist. Keep contemporaneous monetary, fee and lifecycle fields out."""
    features = {
        k: number(f, k)
        for k in (
            "beds",
            "baths",
            "floor",
            "floors",
            "lat",
            "lon",
            "transit",
            "units",
            "built",
            "ph",
        )
    }
    for k, lo, hi in (
        ("built", 1700, 2030),
        ("floor", -2, 120),
        ("floors", 1, 150),
        ("units", 1, 10000),
    ):
        x = features[k]
        features[k] = np.where((x >= lo) & (x <= hi), x, np.nan)
    features["relative_floor"] = features["floor"] / features["floors"]
    features["top"] = features["floor"] - features["floors"]
    features["north"] = features["lat"] + 0.43 * (features["lon"] + 74)
    features["east"] = features["lon"] - 0.69 * (features["lat"] - 40.75)
    for k in ("RENTAL", "CONDO", "CO_OP", "MIXED_USE", "TWOFAMILY", "THREEFAMILY"):
        features[k] = (f.kind == k).to_numpy(dtype=np.float32)
    for k in ("manhattan", "brooklyn", "queens"):
        features[k] = (f.boro == k).to_numpy(dtype=np.float32)
    if detail:
        for k in (
            "sqft",
            "rooms",
            "elevator",
            "private_out",
            "dish",
            "gym",
            "pool",
            "reno",
            "outside",
            "loft",
            "duplex",
            "basement",
            "flex",
            "dishwasher",
            "view",
            "walkup",
            "penthouse",
            "luxury",
            "furnish",
            "regulated",
            "sublet",
            "described",
        ):
            features[k] = number(f, k)
        features["rooms"] = np.where(
            (features["rooms"] > 0) & (features["rooms"] <= 15),
            features["rooms"],
            np.nan,
        )
        for key, values in {
            "doorman": ["full_time", "virtual", "part_time", "unspecified"],
            "hvac": ["central_ac", "mini_split", "ptac", "room_ac"],
            "pets": [
                "not_allowed",
                "approval_required",
                "allowed_restrictions_unknown",
            ],
            "laundry": ["in_building", "in_unit"],
        }.items():
            for value in values:
                features[key + "_" + value] = (f[key] == value).to_numpy(
                    dtype=np.float32
                )
        features["explicit_floor"] = (
            f.floor_status == "explicit_source_floor"
        ).to_numpy(dtype=np.float32)
    return features


def history(
    f: pd.DataFrame, base: np.ndarray, detail: bool = True
) -> dict[str, np.ndarray]:
    """Translate same-property and local observations into comparable market-relative units.

    The frozen reference is a 2014–18 hedonic fit. Differences from that reference
    are observable when an ad opens, and again with a lag when the ad closes.
    No held-out row is scored against a contemporaneous group statistic.
    """
    when = dates(f, "day")
    end = closed(f)
    if not (when[:-1] <= when[1:]).all():
        raise ValueError("Sort the panel by day then listing ID")
    y = np.log(number(f, "rent"))
    net = np.log(number(f, "net"))
    area = pd.factorize(f.area)[0]
    boro = pd.factorize(f.boro)[0]
    beds = f.beds.to_numpy(dtype=np.int64)
    bid = f.bid.to_numpy(dtype=np.int64)
    uid = f.uid.to_numpy()
    line = pd.factorize(f.line)[0]
    if line.max() >= 100000:
        raise ValueError("Too many unit lines")
    line_key = bid * 100000 + line
    line_key = np.where((f.line == "").to_numpy(), -uid.astype(np.int64) - 1, line_key)
    out = {
        "reference": base,
        "day": when.astype(np.float32),
        "month": f.day.dt.month.to_numpy(dtype=np.float32),
        "weekday": f.day.dt.weekday.to_numpy(dtype=np.float32),
        "dom": f.day.dt.day.to_numpy(dtype=np.float32),
    }
    residual = (y - base).clip(-0.70, 0.95)
    # Short windows react to turning points, long windows stabilize sparse segments.
    for name, group, windows in [
        ("city", boro, (10, 35, 100, 365)),
        ("segment", boro * 10 + beds, (35, 180)),
        ("area", area, (35, 180, 365)),
        ("comps", area * 10 + beds, (90, 365)),
    ]:
        h = Past.make(group, when, when)
        for w, (avg, n) in h.means(residual, windows).items():
            out[f"{name}_{w}"] = avg
            out[f"{name}_n{w}"] = n
        if name == "comps":
            out["local_log"] = h.means(y, (180,))[180][0]
    market = np.nan_to_num(out["city_35"])
    out["market"] = market
    out["momentum"] = out["city_10"] - market
    out["season"] = market - out["city_365"]
    out["local_shift"] = out["area_35"] - market
    out["anchor"] = base + market
    premium = y - out["anchor"]
    net_premium = net - out["anchor"]
    h = Past.make(uid, when, when)
    prev = h.last()
    out["gap"] = when - lag(when, prev)
    out["previous"] = lag(y, prev)
    out["previous_market"] = lag(market, prev)
    out["previous_premium"] = lag(premium, prev)
    out["previous_rebased"] = lag(y - market, prev) - base
    out["previous_date"] = lag(when, prev)
    out["previous_beds"] = lag(beds, prev)
    if detail:
        for k in ("baths", "sqft", "rooms", "reno", "regulated", "dish"):
            out["previous_" + k] = lag(number(f, k), prev)
        out["previous_laundry"] = lag(
            f.laundry.map({"in_building": 1, "in_unit": 2})
            .fillna(0)
            .to_numpy(dtype=float),
            prev,
        )
    print("Computing lagged unit, building and line histories", flush=True)
    for label, group, windows in [
        ("property", bid, (45, 365, 3650)),
        ("layout", bid * 10 + beds, (90, 540, 3650)),
        ("stack", line_key, (3650,)),
        ("unit", uid, (3650,)),
    ]:
        h = Past.make(group, when, when)
        last = h.last()
        out[label + "_age"] = when - lag(when, last)
        out[label + "_last"] = lag(premium, last)
        out[label + "_recent"] = lag(y - market, last) - base
        for w, (avg, n) in h.means(premium.clip(-0.75, 0.75), windows).items():
            out[f"{label}_{w}"] = avg
            out[f"{label}_n{w}"] = n
        if label in ("layout", "stack", "property"):
            w = windows[-1]
            out[label + "_rebased"] = h.means(y - market, (w,))[w][0] - base
            out[label + "_disp"] = (
                h.means(premium.clip(-0.75, 0.75) ** 2, (w,))[w][0] - avg**2
            ).clip(0)
            out[label + "_floor"] = h.means(np.nan_to_num(number(f, "floor")), (w,))[w][
                0
            ]
    # Account for repricing, concession regimes and persistent unit differences.
    discount = (net - y).clip(-0.45, 0.45)
    for label, group, windows in [
        ("zone", boro, (28, 90)),
        ("hood", area, (100,)),
        ("building", bid, (120, 1095)),
        ("bed", bid * 10 + beds, (365, 3650)),
        ("apt", uid, (3650,)),
    ]:
        h = Past.make(group, end, when)
        last = h.last()
        for w, (avg, n) in h.means(discount, windows).items():
            out[f"{label}_discount{w}"] = avg
            out[f"{label}_closed{w}"] = n
        if label in ("zone", "hood"):
            out[label + "_closed_premium"] = h.means(
                net_premium.clip(-0.75, 0.75), (windows[0],)
            )[windows[0]][0]
        else:
            out[label + "_net_age"] = when - lag(when, last)
            out[label + "_net_last"] = lag(net_premium, last)
            out[label + "_net_rebased"] = lag(net - market, last) - base
            out[label + "_net_level"] = h.means(
                net_premium.clip(-0.75, 0.75), (windows[-1],)
            )[windows[-1]][0]
            out[label + "_last_discount"] = lag(discount, last)
            if label == "apt":
                out["last_net"] = lag(net, last)
                out["last_net_market"] = lag(market, last)
                out["prior_net_adjusted"] = (
                    out["last_net"] + market - out["last_net_market"]
                )
                out["previous_apt_vs_building"] = lag(
                    net_premium - out["property_3650"], last
                )
                out["previous_apt_vs_beds"] = lag(
                    net_premium - out["layout_3650"], last
                )
                out["prior_year"] = lag(when, last)
                out["second_net"] = lag(net_premium, h.last(2))
                out["peer_shift"] = out["property_365"] - lag(out["property_365"], last)
                out["layout_shift"] = out["layout_540"] - lag(out["layout_540"], last)
                out["area_shift"] = out["area_180"] - lag(out["area_180"], last)
    # All model inputs are numeric. Avoid duplicate arrays and redundant key columns.
    return out
