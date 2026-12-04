"""
The honesty math behind the lead-lag execution guide: guide trades replayed with the bot's rules,
a 95% interval, the out-of-sample p-value, and the Benjamini-Hochberg correction across a run.
Includes the cases where the honest answer is "no edge" or "too early".
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from api.services import lead_lag as ll
from api.services import lead_lag_research as research
from api.tests.test_lead_lag_engine import PARAMS, planted

GUIDE = ll.GuideParams()  # 0.1% follower filter, 0.3% take profit, 0.2% stop


# ---------------------------------------------------------------- statistics


def test_bh_adjust_matches_a_hand_worked_example():
    out = ll.bh_adjust([0.01, 0.04, 0.03, 0.005, None])
    assert [o["q_value"] for o in out[:4]] == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert all(o["passes"] for o in out[:4]) and out[4] is None


def test_bh_adjust_rejects_luck_across_many_pairs():
    # 45 pairs with no edge: evenly spread p-values. The smallest is about 0.02, "significant" on its own.
    p = [(i + 1) / 46 for i in range(45)]
    out = ll.bh_adjust(p)
    assert p[0] < 0.05
    assert not any(o["passes"] for o in out)
    assert ll.bh_adjust([]) == []


def test_oos_p_value():
    assert ll.oos_p_value(0, 0) is None
    assert ll.oos_p_value(8, 10) == pytest.approx(0.0547, abs=1e-4)
    assert ll.oos_p_value(5, 10) > 0.5


def test_mean_ci_is_too_early_on_tiny_samples():
    assert ll.mean_ci([])["mean_pct"] is None
    one = ll.mean_ci([0.5])
    assert one["mean_pct"] == 0.5 and one["low_pct"] is None and one["trades"] == 1
    mixed = ll.mean_ci([1, -1, 1, -1])
    assert mixed["low_pct"] < 0 < mixed["high_pct"] and mixed["win_rate"] == 0.5


# ---------------------------------------------------------------- guide trades on hand-made bars


def bars(leader, follower):
    idx = pd.date_range("2026-06-01 13:30", periods=len(leader), freq="1min", tz="UTC")
    return pd.DataFrame({"a": leader, "b": follower, "day": date(2026, 6, 1)}, index=idx)


def flat(n=20, price=100.0):
    return [price] * n


def simulate(df, allow_short=False, cost_pct=0.1):
    return ll.simulate_guide_trades(df, "a", "b", 1, 3, 0.3, GUIDE, cost_pct, allow_short, cooldown=3)


def jump(series, at, pct):
    return series[:at] + [p * (1 + pct / 100) for p in series[at:]]


def test_take_profit_is_counted_at_the_target_after_a_one_bar_delay():
    leader = jump(flat(), 5, 1.0)  # leader +1% on bar 5
    follower = jump(flat(), 7, 0.5)  # follower +0.5% on bar 7; entry is bar 6's close
    [t] = simulate(bars(leader, follower))
    assert t["exit"] == "take_profit" and t["gross_pct"] == pytest.approx(0.3) and t["net_pct"] == pytest.approx(0.2)


def test_no_trade_when_the_follower_already_moved():
    leader = jump(flat(), 5, 1.0)
    follower = jump(flat(), 5, 0.2)  # moved with the leader, above the 0.1% filter
    assert simulate(bars(leader, follower)) == []


def test_follower_move_inside_the_delay_is_missed():
    leader = jump(flat(), 5, 1.0)
    follower = jump(flat(), 6, 0.5)  # follower moves on bar 6, the bar we enter at: the move is gone
    [t] = simulate(bars(leader, follower))
    assert t["exit"] == "time" and t["net_pct"] == pytest.approx(-0.1)


def test_down_moves_need_shorting():
    leader = jump(flat(), 5, -1.0)
    follower = jump(flat(), 7, -0.5)
    assert simulate(bars(leader, follower)) == []
    [t] = simulate(bars(leader, follower), allow_short=True)
    assert t["side"] == "sell" and t["exit"] == "take_profit"


def test_stop_loss_counts_the_close_which_can_be_worse_than_the_stop():
    leader = jump(flat(), 5, 1.0)
    follower = jump(flat(), 7, -0.5)
    [t] = simulate(bars(leader, follower))
    assert t["exit"] == "stop_loss" and t["gross_pct"] == pytest.approx(-0.5) and t["net_pct"] == pytest.approx(-0.6)


def test_time_exit_pays_the_cost_when_nothing_happens():
    [t] = simulate(bars(jump(flat(), 5, 1.0), flat()))
    assert t["exit"] == "time" and t["gross_pct"] == 0 and t["net_pct"] == pytest.approx(-0.1)


def test_cooldown_and_one_position_at_a_time():
    leader = jump(jump(flat(), 5, 1.0), 6, 1.0)  # two signals in a row: one trade
    assert len(simulate(bars(leader, flat()))) == 1


def test_signal_too_close_to_the_close_is_dropped():
    leader = jump(flat(), 18, 1.0)  # entry on bar 19 leaves no room for the 3-bar time exit
    assert simulate(bars(leader, flat())) == []


# ---------------------------------------------------------------- whole pairs


def cost(bps):
    return lambda ticker: {"bps": bps, "source": "test"}


def test_planted_lead_survives_delay_and_cost():
    leader, follower = planted(n_days=60)
    r = ll.analyze_pair("LEAD", leader, "FOLL", follower, PARAMS, cost_for=cost(10))
    g = r["guide"]
    assert g["rules"] == {
        "threshold_pct": 0.3,
        "lookback_seconds": 60,
        "max_wait_seconds": 300,
        "cooldown_seconds": 300,
        "delay_seconds": 60,
        "follower_max_move_pct": 0.1,
        "take_profit_pct": 0.3,
        "stop_loss_pct": 0.2,
    }
    assert g["cost"] == {"bps": 10, "source": "test"}
    assert g["follower_price"] == pytest.approx(follower.iloc[-1], abs=1e-4)
    assert g["price_date"] == r["details"]["daily"][-1]["day"]
    oos = g["long_only"]["out_of_sample"]
    assert oos["trades"] >= ll.MIN_GUIDE_TRADES
    assert oos["mean_pct"] > 0 and oos["low_pct"] > 0
    assert g["both_sides"]["out_of_sample"]["trades"] > oos["trades"]
    assert sum(oos["exits"].values()) == oos["trades"]
    assert r["oos_p_value"] < 1e-6


def test_noise_has_no_edge_after_costs():
    rng = np.random.default_rng(3)
    leader, _ = planted(n_days=30, seed=1)
    other = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.002, len(leader)))), index=leader.index)
    r = ll.analyze_pair("A", leader, "B", other, PARAMS, cost_for=cost(10))
    oos = r["guide"]["long_only"]["out_of_sample"]
    assert oos["trades"] == 0 or oos["low_pct"] is None or oos["low_pct"] < 0
    assert r["guide"]["long_only"]["all"]["low_pct"] < 0


def test_lead_smaller_than_the_cost_is_not_an_edge():
    leader, follower = planted(n_days=60)
    r = ll.analyze_pair("LEAD", leader, "FOLL", follower, PARAMS, cost_for=cost(50))
    oos = r["guide"]["long_only"]["out_of_sample"]
    assert oos["gross_mean_pct"] > 0  # the follower does follow
    assert oos["mean_pct"] <= 0  # but not by enough to pay 0.5% round trip


def test_default_cost_and_not_enough_data():
    leader, follower = planted()
    assert ll.analyze_pair("LEAD", leader, "FOLL", follower, PARAMS)["guide"]["cost"] == {"bps": 10.0, "source": "default"}
    short = ll.analyze_pair("LEAD", leader.iloc[:300], "FOLL", follower.iloc[:300], PARAMS)
    assert short["status"] == "not_enough_data" and short["guide"] is None and short["oos_p_value"] is None


# ---------------------------------------------------------------- correction on read


def payload(key, run, p=None, oos=(0.7, 40), status="ok"):
    out = {"pair_key": key, "run_date": run, "status": status, "out_of_sample": {"accuracy": oos[0], "events": oos[1]}}
    if p is not None:
        out["oos_p_value"] = p
    return out


def test_with_fdr_corrects_within_each_run_and_fills_old_rows():
    rows = [
        payload("A|B", "2026-06-01", p=0.001),
        payload("A|C", "2026-06-01", p=0.5),
        payload("A|D", "2026-06-01"),  # stored before oos_p_value existed: rebuilt from 70% of 40
        payload("A|E", "2026-06-01", status="not_enough_data"),
        payload("A|B", "2026-05-29", p=0.04),
    ]
    out = research.with_fdr(rows)
    assert out[2]["oos_p_value"] == pytest.approx(ll.oos_p_value(28, 40))
    assert out[0]["fdr"]["passes"] and not out[1]["fdr"]["passes"]
    assert out[0]["fdr"]["pairs_in_run"] == 3 and out[0]["fdr"]["q"] == 0.10
    assert out[3]["fdr"] is None and out[3]["oos_p_value"] is None
    assert out[4]["fdr"]["pairs_in_run"] == 1 and out[4]["fdr"]["passes"]
    assert "fdr" not in rows[0]  # inputs untouched


def test_results_and_history_carry_the_correction(db_session):
    leader, follower = planted(n_days=12)
    day = date(2026, 6, 15)
    for a, b in (("NVDA", "AMD"), ("SPY", "QQQ")):
        r = ll.analyze_pair(a, leader, b, follower, PARAMS, cost_for=cost(10))
        research.store_result(db_session, {**r, "source": "polygon"}, day, "manual")
    latest = research.latest_results(db_session)["results"]
    assert {r["fdr"]["pairs_in_run"] for r in latest} == {2}
    history = research.pair_history(db_session, "AMD", "NVDA")
    assert history["latest"]["fdr"]["pairs_in_run"] == 2 and history["latest"]["details"]
    assert "details" not in history["history"][0] and history["history"][0]["fdr"]
    assert research.pair_history(db_session, "X", "Y") == {"pair_key": "X|Y", "history": [], "latest": None}


# ---------------------------------------------------------------- chart data


def test_path_band_by_hand():
    mean, low, high = ll.path_band([np.array([0.0, 1.0]), np.array([0.0, 3.0])])
    assert mean.tolist() == [0.0, 2.0]
    assert low.tolist() == pytest.approx([0.0, 0.04]) and high.tolist() == pytest.approx([0.0, 3.96])
    one = ll.path_band([np.array([0.0, 1.0])])
    assert one[1] is None and one[2] is None


def test_median_event_is_typical_not_best():
    day = date(2026, 6, 1)
    events = [{"day": day, "time": i, "follower_move_pct": m} for i, m in enumerate([3.0, 1.0, 2.0, 9.0])]
    assert ll.median_event(events, {day})["follower_move_pct"] == 2.0
    assert ll.median_event(events, {date(2026, 6, 2)}) is None


def test_planted_lead_chart_data():
    leader, follower = planted(n_days=30)
    d = ll.analyze_pair("LEAD", leader, "FOLL", follower, PARAMS, cost_for=cost(10))["details"]
    path = d["event_path"]
    assert all(p["follower_low"] <= p["follower_pct"] <= p["follower_high"] for p in path)
    end = path[-1]
    assert end["follower_low"] > 0.1  # the follower clearly moved with the leader
    assert 0 < d["noise_band"] < 0.05
    ex = d["example_event"]
    assert len(ex["points"]) == len(path) and ex["points"][1]["offset_seconds"] == 0  # 1 bar before, then the event
    assert ex["follower_move_pct"] == pytest.approx(ex["points"][-1]["follower_pct"], abs=1e-3)


def test_noise_band_includes_zero():
    rng = np.random.default_rng(3)
    leader, _ = planted(n_days=30, seed=1)
    other = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.002, len(leader)))), index=leader.index)
    d = ll.analyze_pair("A", leader, "B", other, PARAMS, cost_for=cost(10))["details"]
    end = d["event_path"][-1]
    assert end["follower_low"] < 0 < end["follower_high"]
