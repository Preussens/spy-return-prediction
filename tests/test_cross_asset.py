"""Cross-asset and calendar features: timing (no look-ahead) and definitions.
Uses a fake ETF loader so the tests do not need the Kaggle dataset."""

import numpy as np
import pandas as pd
import pytest

import spy_return_prediction.cross_asset as ca


def _fake_prices(n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Date": dates, "Close": 100 * np.cumprod(1 + rng.normal(0, 0.01, n))})


@pytest.fixture
def fake_etfs(monkeypatch):
    store = {}

    def loader(symbol):
        if symbol not in store:
            store[symbol] = _fake_prices(seed=hash(symbol) % 1000)
        return store[symbol].copy()

    monkeypatch.setattr(ca, "load_kaggle_etf", loader)
    return store


def test_group_features_do_not_depend_on_future_etf_prices(fake_etfs, monkeypatch):
    spy = _fake_prices(seed=99)
    featured = spy[["Date"]].copy()
    groups = [g for g in ca.GROUPS if g != "calendar"]
    base, cols = ca.add_cross_asset_features(featured, spy, groups)
    for s in list(fake_etfs):  # perturb every ETF (and SPY) after row 120
        fake_etfs[s].loc[120:, "Close"] *= 1.7
    spy2 = spy.copy()
    spy2.loc[120:, "Close"] *= 0.6
    pert, _ = ca.add_cross_asset_features(featured, spy2, groups)
    pd.testing.assert_frame_equal(base.loc[:119, cols], pert.loc[:119, cols])
    assert base[cols].iloc[100:].notna().all().all()


def test_relative_and_rate_features_match_their_definitions(fake_etfs):
    spy = _fake_prices(seed=99)
    out, _ = ca.add_cross_asset_features(spy[["Date"]].copy(), spy, ["equity_relative", "rates"])
    i = 150
    iwm, tlt, shy = (fake_etfs[s]["Close"] for s in ("IWM", "TLT", "SHY"))
    r = lambda c: c.iloc[i] / c.iloc[i - 21] - 1  # noqa: E731
    assert out["iwm_minus_spy_21"].iloc[i] == pytest.approx(r(iwm) - r(spy["Close"]))
    assert out["curve_proxy_21"].iloc[i] == pytest.approx(r(tlt) - r(shy))


def test_missing_etf_days_are_never_filled_from_the_future(monkeypatch):
    spy = _fake_prices(60)
    etf = _fake_prices(60, seed=5).drop(index=range(30, 40))  # 10-day gap
    monkeypatch.setattr(ca, "load_kaggle_etf", lambda s: etf.copy())
    out, _ = ca.add_cross_asset_features(spy[["Date"]].copy(), spy, ["gold"])
    # Within 5 calendar days of the last known close, that (past) close is used:
    # on SPY row 31 the latest GLD close is row 29's, so the 5-day return there is
    # close[29] / close[26] - 1. Beyond the tolerance: NaN, never a later value.
    gld = etf.set_index(etf.index)["Close"]
    assert out["gld_ret_5"].iloc[31] == pytest.approx(gld.loc[29] / gld.loc[26] - 1)
    assert np.isnan(out["gld_ret_5"].iloc[36])


def test_calendar_describes_the_next_trading_day():
    dates = pd.Series(pd.to_datetime(["2015-01-29", "2015-01-30", "2015-02-02", "2015-02-03",
                                      "2015-02-04", "2015-02-05", "2015-02-06"]))
    cal = ca.calendar_features(dates)
    # forecast made Fri 2015-01-30 is for Mon 2015-02-02 (turn of month)
    row = cal.loc[pd.Timestamp("2015-01-30")]
    assert row["next_is_mon"] == 1 and row["next_is_turn_of_month"] == 1
    # made Thu 2015-01-29 for Fri 2015-01-30 = last trading day of January
    row = cal.loc[pd.Timestamp("2015-01-29")]
    assert row[["next_is_mon", "next_is_tue", "next_is_wed", "next_is_thu"]].sum() == 0
    assert row["next_is_turn_of_month"] == 1
    # made Wed 2015-02-04 for Thu 2015-02-05 = 4th trading day of February
    assert cal.loc[pd.Timestamp("2015-02-04"), "next_is_turn_of_month"] == 0
    assert cal.iloc[-1].isna().all()  # next trading day unknown


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError):
        ca.add_cross_asset_features(pd.DataFrame({"Date": []}), _fake_prices(), ["vix"])
