from copy import deepcopy
from datetime import date

import pytest

from rentfrontier import price_prefix


FIRST = date(2020, 1, 1)
CUTOFF = date(2020, 2, 1)


def pick(events, *, first_day=FIRST, first_ask=2000.0, cutoff=CUTOFF):
    return price_prefix.pick(first_day, first_ask, cutoff, events)


def test_empty_prefix_returns_opening_ask():
    assert pick([]) == (FIRST, 2000.0, "empty")


def test_unsorted_events_choose_latest_instant_and_reported_local_date():
    events = [
        {"changedAt": "2020-01-20T10:00:00-05:00", "price": 2150},
        {"changedAt": "2020-01-12T23:30:00-08:00", "price": 2100},
        {"changedAt": "2020-01-20T14:00:00Z", "price": 2200},
    ]
    # The first and third timestamps are the same instant. The later instant
    # is Jan 20 15:00 UTC, whose reported date is still Jan 20.
    assert pick(events) == (date(2020, 1, 20), 2150.0, "change")


def test_same_instant_duplicate_equal_prices_are_accepted():
    events = [
        {"changedAt": "2020-01-10T12:00:00Z", "price": 2100},
        {"changedAt": "2020-01-10T07:00:00-05:00", "price": 2100.0},
    ]
    assert pick(events) == (date(2020, 1, 10), 2100.0, "change")


def test_different_prices_at_latest_instant_return_tie():
    events = [
        {"changedAt": "2020-01-10T12:00:00Z", "price": 2100},
        {"changedAt": "2020-01-10T07:00:00-05:00", "price": 2200},
    ]
    assert pick(events) == (FIRST, 2000.0, "tie")


@pytest.mark.parametrize(
    "stamp",
    [
        "2020-01-01T00:00:00",  # naïve
        "not-a-timestamp",
        None,
        "",
    ],
)
def test_bad_timestamp_raises_even_if_event_would_be_outside_prefix(stamp):
    with pytest.raises(ValueError):
        pick([{"changedAt": stamp, "price": 2100}])


def test_local_date_and_utc_date_must_both_be_before_cutoff():
    # Local Jan 31, but UTC Feb 1: excluded by the UTC cutoff.
    late_utc = {"changedAt": "2020-01-31T23:30:00-02:00", "price": 2100}
    # UTC Jan 31, but reported local date Feb 1: excluded by local cutoff.
    late_local = {"changedAt": "2020-02-01T00:30:00+02:00", "price": 2200}
    assert pick([late_utc, late_local]) == (FIRST, 2000.0, "empty")


def test_event_on_first_day_is_included_and_before_first_day_is_excluded():
    events = [
        {"changedAt": "2019-12-31T23:59:00Z", "price": 2400},
        {"changedAt": "2020-01-01T00:00:00-08:00", "price": 2100},
    ]
    assert pick(events) == (date(2020, 1, 1), 2100.0, "change")


@pytest.mark.parametrize(
    "bad_price", [0, -1, float("inf"), float("-inf"), float("nan"), "bad"]
)
def test_invalid_latest_price_returns_range_without_looking_earlier(bad_price):
    events = [
        {"changedAt": "2020-01-10T12:00:00Z", "price": 2100},
        {"changedAt": "2020-01-20T12:00:00Z", "price": bad_price},
    ]
    assert pick(events) == (FIRST, 2000.0, "range")


@pytest.mark.parametrize("price", [999, 4001])
def test_latest_price_outside_half_to_double_opening_range_is_rejected(price):
    assert pick([{"changedAt": "2020-01-20T12:00:00Z", "price": price}]) == (
        FIRST,
        2000.0,
        "range",
    )


def test_invalid_nonfinal_price_does_not_affect_latest_eligible_price():
    events = [
        {"changedAt": "2020-01-10T12:00:00Z", "price": float("nan")},
        {"changedAt": "2020-01-20T12:00:00Z", "price": 2200},
    ]
    assert pick(events) == (date(2020, 1, 20), 2200.0, "change")


@pytest.mark.parametrize("opening", [0, -1, float("inf"), float("nan")])
def test_invalid_opening_ask_raises(opening):
    with pytest.raises(ValueError):
        pick([], first_ask=opening)


def test_cutoff_must_follow_first_day():
    with pytest.raises(ValueError):
        pick([], cutoff=FIRST)
    with pytest.raises(ValueError):
        pick([], cutoff=date(2019, 12, 31))


def test_events_are_not_mutated():
    events = [
        {"changedAt": "2020-01-20T12:00:00Z", "price": 2200},
        {"changedAt": "2020-01-10T12:00:00Z", "price": 2100},
    ]
    original = deepcopy(events)
    assert pick(events) == (date(2020, 1, 20), 2200.0, "change")
    assert events == original
