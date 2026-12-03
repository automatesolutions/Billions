"""Slow bad news: results after costs, honesty checks, verdicts, storage, and endpoints. No network."""

import json
from datetime import date, timezone

import numpy as np
import pandas as pd
import pytest

from api.services import slow_bad_news as sbn
from api.services import slow_bad_news_research as research
from api.tests.test_slow_bad_news import frame, universe

NY = "America/New_York"


@pytest.fixture(scope="module")
def planted():
    """Six years of a universe where slow slides keep going. Prices start high so sliders stay above $3."""
    return universe(days=1500, start=5000.0)


@pytest.fixture(scope="module")
def planted_run(planted):
    close, volume = planted
    return sbn.run(close, volume, None)


def by_key(payload, key):
    return next(v for v in payload["variants"] if v["key"] == key)


# ---------------------------------------------------------------- costs and the split


def test_costs_by_hand():
    c = sbn.Costs(stock_bps=10, hedge_bps=2, borrow_pct_year=0.5)
    assert c.per_period(21) == pytest.approx(0.0012 + 0.005 * 21 / 252)
    # The group fell 3% behind the benchmark: the hedged short makes 3% minus costs.
    assert sbn.short_net(-0.03, 21, c) == pytest.approx(0.03 - c.per_period(21))
    assert sbn.short_net(0.0, 21, c) < 0  # no move: you only pay


def test_split_keeps_the_newest_periods_for_judging():
    rows = list(range(10))
    ins, oos = sbn.split_periods(rows, 0.7)
    assert ins == list(range(7)) and oos == [7, 8, 9]


def test_p_value():
    assert sbn.p_value_greater([0.01] * 3 + [0.02] * 3) < 0.001
    assert sbn.p_value_greater([-0.01, 0.01, -0.02, 0.02]) == pytest.approx(0.5)
    assert sbn.p_value_greater([0.01]) is None
    assert sbn.p_value_greater([0.01, 0.01]) is None  # no spread: nothing to test


def test_random_baseline_by_hand():
    # Pool of four stocks; the group picked the two worst. Any random pair does worse for the short than that.
    pool = np.array([-0.10, -0.08, 0.02, 0.04])
    row = {"excess": -0.09, "size": 2, "pool": pool, "benchmark_return": 0.0}
    assert sbn.random_beat_share([row] * 5, draws=200) > 0.8
    # The group picked the two best: almost every random pair is a better short.
    best = {**row, "excess": 0.03}
    assert sbn.random_beat_share([best] * 5, draws=200) < 0.05
    assert sbn.random_beat_share([]) is None
    assert sbn.random_beat_share([row] * 5, draws=50, seed=1) == sbn.random_beat_share([row] * 5, draws=50, seed=1)


# ---------------------------------------------------------------- verdicts


def test_planted_slow_slide_passes_every_check(planted_run):
    primary = by_key(planted_run, "slow_63")
    oos = primary["out_of_sample"]
    assert primary["primary"] and planted_run["primary"] == "slow_63"
    assert oos["periods"] >= sbn.MIN_OOS_PERIODS
    assert oos["low_pct"] > 0 and oos["avoided_pct"] > 0
    assert oos["beats_random"] >= 0.95
    assert primary["fdr"]["passes"]
    assert primary["verdict"] == {"state": "paper_test", "reasons": []}
    assert primary["path"][0]["excess_pct"] == pytest.approx(0, abs=1e-9)
    assert primary["path"][-1]["excess_pct"] < 0  # the group keeps falling behind after entry


def test_slow_slides_beat_sudden_drops(planted_run):
    # Losers are few here, so the sudden half still holds some sliders. The slow half is the better short.
    slow, sudden = by_key(planted_run, "slow_63"), by_key(planted_run, "sudden_63")
    assert slow["out_of_sample"]["mean_pct"] > sudden["out_of_sample"]["mean_pct"]


def test_noise_is_not_significant():
    rng = np.random.default_rng(9)
    close, volume = frame(rng.normal(0, 0.01, (1700, 60)))  # enough months for every version
    payload = sbn.run(close, volume, None)
    states = {v["key"]: v["verdict"]["state"] for v in payload["variants"]}
    assert set(states.values()) == {"not_significant"}
    assert any("correct for the 6 versions" in r for r in by_key(payload, "slow_63")["verdict"]["reasons"])


def test_an_edge_smaller_than_the_cost_is_not_significant(planted):
    close, volume = planted
    expensive = sbn.Costs(stock_bps=900)  # 9% a round trip, more than the planted slide makes in a month
    result = sbn.evaluate(sbn.periods(close, volume, sbn.PRIMARY), sbn.PRIMARY, costs=expensive)
    assert result["out_of_sample"]["avoided_pct"] > 0  # the slide is still there
    v = sbn.verdict(result, {"passes": True})
    assert v["state"] == "not_significant"
    assert v["reasons"][0].startswith("After costs, the average month on the newest data was -")


def test_short_history_is_too_early():
    close, volume = universe(days=400)
    payload = sbn.run(close, volume, None)
    v = by_key(payload, "slow_63")["verdict"]
    assert v["state"] == "too_early"
    assert v["reasons"][0].startswith("Only ") and "We need at least 20" in v["reasons"][0]


def test_steady_result_is_required():
    result = {
        "in_sample": {"mean_pct": -0.5},
        "out_of_sample": {"periods": 30, "mean_pct": 1.0, "low_pct": 0.2, "high_pct": 1.8, "beats_random": 0.99},
    }
    steady = "It lost money on the older months, so the newest result isn't steady."
    assert sbn.verdict(result, {"passes": True})["reasons"] == [steady]
    result["in_sample"]["mean_pct"] = 0.4
    assert sbn.verdict(result, {"passes": True})["state"] == "paper_test"
    assert sbn.verdict(result, None)["state"] == "not_significant"
    result["out_of_sample"]["beats_random"] = 0.9
    assert "It beat 90% of random groups of the same size. We need 95%." in sbn.verdict(result, {"passes": True})["reasons"]


# ---------------------------------------------------------------- payload, list, and ticker lookup


def test_payload_is_json_and_carries_the_rules(planted_run):
    text = json.dumps(planted_run)
    assert "NaN" not in text
    assert planted_run["rules"]["hold_days"] == 21 and planted_run["rules"]["delay_days"] == 1
    assert planted_run["costs"]["per_period_pct"] == pytest.approx(sbn.Costs().per_period() * 100, abs=1e-4)
    assert len(planted_run["variants"]) == 6
    slow = [r for r in planted_run["today"] if r["group"] == "slow"]
    assert slow and all(r["past_return_pct"] < 0 for r in planted_run["today"])
    series = by_key(planted_run, "slow_63")["series"]
    assert [s["date"] for s in series] == sorted(s["date"] for s in series)
    assert series[-1]["out_of_sample"] and not series[0]["out_of_sample"]


def test_ticker_status(planted_run):
    listed = planted_run["today"][0]["ticker"]
    assert sbn.ticker_status(planted_run, listed)["listed"] is True
    assert sbn.ticker_status(planted_run, "ZZZZ") == {
        "status": "ok", "ticker": "ZZZZ", "listed": False, "price_date": planted_run["price_date"]
    }
    assert sbn.ticker_status(None, "AAPL") == {"status": "not_run", "ticker": "AAPL"}


def test_spy_benchmark_is_used():
    close, volume = universe(days=500)
    spy = pd.Series(np.linspace(400, 480, len(close)), index=close.index)
    assert sbn.run(close, volume, spy)["benchmark"] == "SPY"


# ---------------------------------------------------------------- weekly job, storage, endpoints


@pytest.mark.parametrize(
    "local, last, due",
    [
        ("2026-12-04 16:30", None, None),  # Friday, before close + 40 min
        ("2026-12-04 16:45", None, date(2026, 12, 4)),
        ("2026-12-05 18:00", None, None),  # Saturday
        ("2026-12-11 17:00", date(2026, 12, 4), date(2026, 12, 11)),  # a week later
        ("2026-12-10 17:00", date(2026, 12, 4), None),  # only six days
    ],
)
def test_run_due(local, last, due):
    now = pd.Timestamp(local, tz=NY).to_pydatetime().astimezone(timezone.utc)
    assert research.run_due(now, last) == due


def test_refresh_splits_out_spy_and_stores(db_session, monkeypatch):
    close, volume = universe(days=500)
    close["SPY"] = np.linspace(400, 480, len(close))
    volume["SPY"] = 1e8
    calls = {}

    def fake_download(symbols, period):
        calls["symbols"], calls["period"] = symbols, period
        return close, volume

    monkeypatch.setattr(research, "fetch_universe", lambda: list(close.columns[:-1]) + ["SPY"])
    monkeypatch.setattr(research, "download_prices", fake_download)
    payload = research.refresh(db_session, years=10)
    assert calls["period"] == "10y" and calls["symbols"].count("SPY") == 1
    assert payload["benchmark"] == "SPY" and payload["symbols"] == close.shape[1] - 1
    stored = research.latest(db_session)
    assert stored["price_date"] == payload["price_date"] and stored["computed_at"]


def test_job_runs_once_when_due(db_session, test_db, monkeypatch):
    runs = []
    monkeypatch.setattr(research, "refresh", lambda db: runs.append(1) or {"ok": True})
    job = research.WeeklyJob(session_factory=test_db)
    now = pd.Timestamp("2026-12-04 17:00", tz=NY).to_pydatetime()
    assert job.run_if_due(now) == {"ok": True}
    assert job.run_if_due(now) is None  # same day: not again
    assert runs == [1]


def test_endpoints(client, db_session, planted_run):
    assert client.get("/api/v1/slow-bad-news").json() == {"status": "not_run"}
    research.store(db_session, planted_run)
    data = client.get("/api/v1/slow-bad-news").json()
    assert data["primary"] == "slow_63" and len(data["variants"]) == 6
    ticker = planted_run["today"][0]["ticker"]
    assert client.get(f"/api/v1/slow-bad-news/stock/{ticker.lower()}").json()["listed"] is True
    assert client.get("/api/v1/slow-bad-news/stock/$$").status_code == 422


def test_hand_run_refuses_the_real_database():
    source = open(research.__file__, encoding="utf-8").read()
    assert 'if "billions.db" in settings.DATABASE_URL' in source
