"""Score-time input contracts, including privacy of withheld prices and closures."""

import pandas as pd
import pytest

from rent_scm.forecast import INPUTS, mask, verify


def stream():
    f = pd.DataFrame({name: [1] * 5 for name in INPUTS})
    f.listing_id = [1, 2, 3, 4, 5]
    f.day = pd.to_datetime(
        ["2025-09-01", "2026-01-01", "2026-07-01", "2026-07-01", "2026-07-02"]
    )
    f["end_day"] = pd.to_datetime(
        ["2025-10-01", "2026-06-24", "2026-07-08", None, None]
    )
    f["net"] = [1900.0, 2200.0, 3300.0, 3800.0, 3500.0]
    f["rent"] = [2000.0, 2500.0, 3500.0, 4000.0, 3700.0]
    f["gross"] = f.net
    return f


def test_unlabeled_batch_excludes_late_price_and_same_day_peers(tmp_path):
    f = stream()
    history, ads, out = [
        tmp_path / k for k in ("p.parquet", "ads.parquet", "o.parquet")
    ]
    f.to_parquet(history)
    f.iloc[2:4][INPUTS].to_parquet(ads)
    assert mask(history, ads, out) == "2026-07-01"
    result = pd.read_parquet(out).sort_values("listing_id")
    assert list(result.net) == [1900.0, 2500.0, 1.0, 1.0]
    assert list(result.rent) == [2000.0, 2500.0, 1.0, 1.0]
    assert list(result.end_day.isna()) == [False, True, True, True]
    assert result.gross.isna().all()


def test_unlabeled_batch_rejects_more_than_one_day(tmp_path):
    f = stream()
    src = tmp_path / "source.parquet"
    f.to_parquet(src)
    with pytest.raises(ValueError, match="one non-empty day"):
        mask(src, src, tmp_path / "out.parquet")


def test_replay_agreement_requires_all_components(tmp_path):
    f = stream()
    for k in ("net_mu", "rent_mu", "net_scale", "rent_scale", "p_change"):
        f[k] = 1.0
    f.to_parquet(tmp_path / "predictions.parquet")
    single = tmp_path / "masked.parquet"
    f.iloc[2:4].to_parquet(single)
    assert verify(tmp_path, single)["rows"] == 2
    f.loc[2, "p_change"] = 0.5
    f.iloc[2:4].to_parquet(single)
    with pytest.raises(AssertionError):
        verify(tmp_path, single)


def test_prior_occurrence_of_same_listing_cannot_supply_own_features(tmp_path):
    f = stream()
    history, ads = tmp_path / "history.parquet", tmp_path / "ads.parquet"
    f.to_parquet(history)
    f.iloc[[2]][INPUTS].assign(listing_id=1).to_parquet(ads)
    with pytest.raises(ValueError, match="already in"):
        mask(history, ads, tmp_path / "out.parquet")


def test_batch_cannot_replace_model_predictions(tmp_path):
    from rent_scm.forecast import run_batch

    source = tmp_path / "panel.parquet"
    with pytest.raises(ValueError, match="overwrite"):
        run_batch(source, None, tmp_path, tmp_path / "predictions.parquet", False)
