"""Slow bad news: signal math on hand-made prices. No network."""

import numpy as np
import pandas as pd
import pytest

from api.services import slow_bad_news as sbn


def frame(returns: np.ndarray, start: float = 50.0, dollar_volume: float = 1e8):
    """Closes and volumes from a (days × stocks) array of daily returns. Volume gives `dollar_volume` a day."""
    days, n = returns.shape
    index = pd.bdate_range("2020-01-01", periods=days + 1)
    cols = [f"S{i:02d}" for i in range(n)]
    close = pd.DataFrame(start * np.vstack([np.ones(n), np.cumprod(1 + returns, axis=0)]), index=index, columns=cols)
    volume = dollar_volume / close
    return close, volume


def universe(days=500, sliders=10, crashers=10, others=40, seed=1, slide=-0.003, start=50.0):
    """
    Sliders drift down on many small days, all the time, so a slow slide keeps going.
    Crashers drop 12% now and then and otherwise drift up, so a sudden drop is followed by recovery.
    """
    rng = np.random.default_rng(seed)
    n = sliders + crashers + others
    r = rng.normal(0, 0.01, (days, n))
    r[:, :sliders] = rng.normal(slide, 0.004, (days, sliders))
    jumps = rng.random((days, crashers)) < 0.02
    r[:, sliders : sliders + crashers] = np.where(jumps, -0.12, rng.normal(0.003, 0.006, (days, crashers)))
    return frame(r, start=start)


# ---------------------------------------------------------------- information discreteness


def test_id_by_hand():
    slow = [-0.01] * 10 + [0.005] * 2  # 10 down days, 2 up: total down
    assert sbn.information_discreteness(slow) == pytest.approx(-(10 / 12 - 2 / 12))
    sudden = [-0.3] + [0.01] * 11  # one big drop, 11 small up days: still down overall
    assert sbn.information_discreteness(sudden) == pytest.approx(-(1 / 12 - 11 / 12))
    rally = [0.01] * 9 + [-0.01] * 3  # a steady rise is also "continuous": low ID, whatever the direction
    assert sbn.information_discreteness(rally) == pytest.approx(3 / 12 - 9 / 12)
    assert sbn.information_discreteness([0.0, 0.0]) == 0.0
    assert sbn.information_discreteness([0.0, -0.01, np.nan]) == pytest.approx(-(0.5 - 0))
    assert np.isnan(sbn.information_discreteness([]))


def test_vectorized_id_matches_the_formula():
    close, volume = universe(days=200)
    t = 150
    f = sbn.formation(close, volume, t, 63)
    for s in ["S00", "S10", "S30"]:
        daily = close[s].iloc[t - 63 : t + 1].pct_change().iloc[1:].to_numpy()
        assert f.loc[s, "id"] == pytest.approx(sbn.information_discreteness(daily))


# ---------------------------------------------------------------- formation


def test_formation_uses_no_future_data():
    close, volume = universe(days=300)
    t = 200
    before = sbn.formation(close, volume, t, 63)
    garbage_close, garbage_volume = close.copy(), volume.copy()
    garbage_close.iloc[t + 1 :] = 1e6
    garbage_volume.iloc[t + 1 :] = 0
    pd.testing.assert_frame_equal(before, sbn.formation(garbage_close, garbage_volume, t, 63))


def test_formation_drops_cheap_thin_and_gappy_stocks():
    close, volume = universe(days=200)
    t = 150
    close.loc[:, "S20"] = 2.0  # under $3
    volume.loc[:, "S21"] = 1.0  # almost no volume
    close.iloc[t - 10, close.columns.get_loc("S22")] = np.nan  # a gap inside the window
    f = sbn.formation(close, volume, t, 63)
    assert not {"S20", "S21", "S22"} & set(f.index)
    assert "S23" in f.index
    assert sbn.formation(close, volume, 10, 63).empty  # not enough history yet


def test_groups_split_slow_and_sudden_losers():
    close, volume = universe(days=300)
    f = sbn.formation(close, volume, 250, 63)
    g = sbn.split_groups(f)
    assert set(g["slow"]) | set(g["sudden"]) == set(g["all"])
    assert not set(g["slow"]) & set(g["sudden"])
    assert all(f.loc[s, "past_return"] < 0 for s in g["all"])
    sliders = {f"S{i:02d}" for i in range(10)}
    assert g["slow"] and set(g["slow"]) <= sliders  # every slow pick is a planted slider
    assert sbn.split_groups(f.iloc[:3]) == {"slow": [], "sudden": [], "all": []}  # too few to judge


def test_groups_skip_when_nobody_lost_money():
    f = pd.DataFrame({"past_return": np.linspace(0.01, 0.2, 30), "id": 0.1}, index=[f"S{i}" for i in range(30)])
    assert sbn.split_groups(f)["all"] == []


# ---------------------------------------------------------------- holding returns and periods


def test_holding_return_uses_the_last_close_when_a_stock_stops_trading():
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0], "B": [10.0, 5.0, np.nan]})
    r = sbn.holding_returns(close, ["A", "B"], 0, 2)
    assert r["A"] == pytest.approx(0.2)
    assert r["B"] == pytest.approx(-0.5)


def test_periods_do_not_overlap_and_enter_one_day_late():
    rows = sbn.formation_rows(300, 63, hold=21, delay=1)
    assert rows[0] == 63 and all(b - a == 21 for a, b in zip(rows, rows[1:]))
    assert rows[-1] + 1 + 21 <= 299
    close, volume = universe(days=300)
    ps = sbn.periods(close, volume, sbn.Variant(63, "slow"))
    for p, q in zip(ps, ps[1:]):
        assert p["exit"] <= q["entry"]
    assert all(close.index.get_loc(p["entry"]) == close.index.get_loc(p["date"]) + 1 for p in ps)


def test_planted_slow_slide_keeps_going_and_sudden_drops_recover():
    close, volume = universe(days=800)
    slow = sbn.periods(close, volume, sbn.Variant(63, "slow"))
    sudden = sbn.periods(close, volume, sbn.Variant(63, "sudden"))
    assert len(slow) >= 30
    assert np.mean([p["excess"] for p in slow]) < -0.02  # the slide continues against the average stock
    assert np.mean([p["excess"] for p in sudden]) > np.mean([p["excess"] for p in slow])


def test_noise_has_no_continuation():
    rng = np.random.default_rng(3)
    close, volume = frame(rng.normal(0, 0.01, (800, 60)))
    slow = [p["excess"] for p in sbn.periods(close, volume, sbn.Variant(63, "slow"))]
    mean, se = np.mean(slow), np.std(slow, ddof=1) / np.sqrt(len(slow))
    assert abs(mean) < 2.5 * se  # inside the noise: no edge to find


def test_benchmark_can_be_spy():
    close, volume = universe(days=300)
    spy = pd.Series(np.linspace(400, 440, len(close)), index=close.index)
    p = sbn.periods(close, volume, sbn.Variant(63, "all"), benchmark=spy)[0]
    entry, exit_ = close.index.get_loc(p["entry"]), close.index.get_loc(p["exit"])
    assert p["benchmark_return"] == pytest.approx(spy.iloc[exit_] / spy.iloc[entry] - 1)
    assert p["excess"] == pytest.approx(p["group_return"] - p["benchmark_return"])


def test_today_lists_slowest_slides_first():
    close, volume = universe(days=300)
    t = sbn.today(close, volume)
    assert list(t["id"]) == sorted(t["id"])
    assert set(t["group"]) <= {"slow", "sudden"}
    assert t.iloc[0]["group"] == "slow"
    assert len(sbn.VARIANTS) == 6
