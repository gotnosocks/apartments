"""The onefit evidence population must remain identical during unit tests."""

import pandas as pd
import pytest

from rentfrontier.splits import one_fit_split


def frame():
    return pd.DataFrame(
        dict(
            audit_id=list("abcdef"),
            building=["A"] * 5 + ["B"],
            unit_id=["a", "a", "b", "b", "c", "other"],
            price_at=pd.to_datetime(
                [
                    "2019-01-01",
                    "2021-01-01",
                    "2020-01-01",
                    "2024-01-01",
                    "2025-01-01",
                    "2024-01-01",
                ],
                utc=True,
            ),
            open=[False, False, False, False, True, False],
        ),
        index=[8, 1, 2, 6, 9, 10],
    )


def test_onefit_original_population_unchanged_after_splitting():
    df = frame()
    before = one_fit_split(df, fraction=1.0)
    assert before.tolist() == [False, True, False, True, True, False]
    moved = df.assign(onefit_reference_unit_id=df.unit_id)
    moved.loc[1, "unit_id"] = "d"
    assert one_fit_split(moved, fraction=1.0).tolist() == before.tolist()
    assert not one_fit_split(
        moved.drop(columns="onefit_reference_unit_id"), fraction=1.0
    )[1]
    assert moved.loc[1, "unit_id"] == "d"


@pytest.mark.parametrize("year", [2021, 2023])
def test_onefit_blocks_later_or_same_day_training_history(year):
    df = frame()
    df.loc[2, "price_at"] = pd.Timestamp(f"{year}-01-01", tz="UTC")
    moved = df.assign(onefit_reference_unit_id=df.unit_id)
    moved.loc[[2, 10], "unit_id"] = "a"
    with pytest.raises(ValueError, match="concurrent"):
        one_fit_split(moved, fraction=1.0)


def test_earlier_training_history_and_other_building_are_safe():
    df = frame()
    moved = df.assign(onefit_reference_unit_id=df.unit_id)
    moved.loc[[2, 10], "unit_id"] = "a"
    assert (
        one_fit_split(moved, fraction=1.0).tolist()
        == one_fit_split(df, fraction=1.0).tolist()
    )
    moved.loc[8, "onefit_reference_unit_id"] = None
    with pytest.raises(ValueError, match="complete unit IDs"):
        one_fit_split(moved, fraction=1.0)
