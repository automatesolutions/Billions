"""
Slow bad news: do stocks that slide on many small down days keep underperforming?

The idea: people don't like to think bad things are happening, so bad news that arrives a little at a
time gets less attention than one loud drop (Da, Gurun & Warachka 2014, "Frog in the Pan"; Hong, Lim &
Stein 2000). If that's true, a slow slide should keep going for weeks, while a sudden drop is noticed.

Everything here is pure: closes and volumes in, tables out. Each formation date uses data up to that
close only. Entry is one day later, so a signal is never traded on the close that made it.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from api.services.lead_lag import FDR_Q, bh_adjust, mean_ci, path_band

LOOKBACKS = (63, 126)  # about 3 and 6 months of trading days
HOLD_DAYS = 21  # about 1 month
DELAY_DAYS = 1  # enter at the next close after the signal
LOSER_SHARE = 0.2  # losers are the bottom 20% of past returns
MIN_PRICE = 3.0
MIN_DOLLAR_VOLUME = 15e6  # median daily dollar volume over LIQUIDITY_WINDOW
LIQUIDITY_WINDOW = 20
GROUPS = ("slow", "sudden", "all")
MIN_GROUP = 5  # fewer losers than this on a date: skip the date


@dataclass(frozen=True)
class Variant:
    lookback: int
    group: str

    @property
    def key(self) -> str:
        return f"{self.group}_{self.lookback}"


VARIANTS = tuple(Variant(lb, g) for lb in LOOKBACKS for g in GROUPS)


def information_discreteness(returns: np.ndarray) -> float:
    """
    Da, Gurun & Warachka's ID: sign(total move) × (share of down days − share of up days).
    Flat days count in the total but on neither side. For a loser, a low (negative) ID means the decline
    came as many small down days, a slow slide. A high ID means a few big drops did the damage.
    """
    r = np.asarray(returns, float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return float("nan")
    total = float(np.prod(1.0 + r) - 1.0)
    if total == 0:
        return 0.0
    down = float((r < 0).mean())
    up = float((r > 0).mean())
    return float(np.sign(total) * (down - up))


def formation(close: pd.DataFrame, volume: pd.DataFrame, t: int, lookback: int) -> pd.DataFrame:
    """
    Every liquid stock on row `t`, using rows up to `t` only: its past return over `lookback` days,
    its ID, price, and median dollar volume. Stocks with any gap in the window are left out.
    """
    if t < max(lookback, LIQUIDITY_WINDOW):
        return pd.DataFrame(columns=["past_return", "id", "price", "dollar_volume"])
    window = close.iloc[t - lookback : t + 1]
    complete = window.notna().all()
    price = close.iloc[t]
    dollar_volume = (close.iloc[t - LIQUIDITY_WINDOW + 1 : t + 1] * volume.iloc[t - LIQUIDITY_WINDOW + 1 : t + 1]).median()
    ok = complete & (price >= MIN_PRICE) & (dollar_volume >= MIN_DOLLAR_VOLUME)
    symbols = ok[ok].index
    if len(symbols) == 0:
        return pd.DataFrame(columns=["past_return", "id", "price", "dollar_volume"])
    w = window[symbols]
    daily = w.pct_change().iloc[1:]
    # information_discreteness for every column at once; the window has no gaps here.
    past = w.iloc[-1] / w.iloc[0] - 1.0
    discreteness = np.sign(past) * ((daily < 0).mean() - (daily > 0).mean())
    return pd.DataFrame(
        {
            "past_return": past,
            "id": discreteness,
            "price": price[symbols],
            "dollar_volume": dollar_volume[symbols],
        },
        index=symbols,
    )


def split_groups(frame: pd.DataFrame, loser_share: float = LOSER_SHARE) -> Dict[str, List[str]]:
    """
    Losers are the bottom `loser_share` of past returns, and below zero. Among losers, "slow" is the half with
    the lowest ID (many small down days) and "sudden" the rest. Ties at the median go to "slow".
    """
    empty = {g: [] for g in GROUPS}
    if frame.empty:
        return empty
    cut = frame["past_return"].quantile(loser_share)
    losers = frame[(frame["past_return"] <= cut) & (frame["past_return"] < 0)]
    if len(losers) < MIN_GROUP:
        return empty
    median = losers["id"].median()
    slow = losers[losers["id"] <= median]
    sudden = losers[losers["id"] > median]
    return {
        "slow": sorted(slow.index),
        "sudden": sorted(sudden.index),
        "all": sorted(losers.index),
    }


def holding_returns(close: pd.DataFrame, symbols: List[str], entry: int, exit_: int) -> pd.Series:
    """
    Return from the close on row `entry` to the close on row `exit_`, per symbol. If a stock stops trading
    inside the hold, its last close counts as the exit, which is what a holder would have had at best.
    """
    if not symbols:
        return pd.Series(dtype=float)
    path = close.iloc[entry : exit_ + 1][symbols]
    start = path.iloc[0]
    end = path.ffill().iloc[-1]
    return (end / start - 1.0).dropna()


def formation_rows(n_rows: int, lookback: int, hold: int = HOLD_DAYS, delay: int = DELAY_DAYS) -> List[int]:
    """Signal rows spaced `hold` apart, so holds don't overlap and each period is independent."""
    first = max(lookback, LIQUIDITY_WINDOW)
    return [t for t in range(first, n_rows) if (t - first) % hold == 0 and t + delay + hold <= n_rows - 1]


def periods(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    variant: Variant,
    benchmark: Optional[pd.Series] = None,
    hold: int = HOLD_DAYS,
    delay: int = DELAY_DAYS,
) -> List[Dict]:
    """
    One row per non-overlapping period: the group's equal-weight return and the benchmark's over the same hold.
    The benchmark is SPY when given (what you'd hedge with), else the average liquid stock.
    `excess` is group minus benchmark; below zero means the group did worse.
    """
    out = []
    for t in formation_rows(len(close), variant.lookback, hold, delay):
        frame = formation(close, volume, t, variant.lookback)
        members = split_groups(frame)[variant.group]
        if not members:
            continue
        entry, exit_ = t + delay, t + delay + hold
        pool = holding_returns(close, list(frame.index), entry, exit_)
        group = pool[pool.index.isin(members)]
        if group.empty:
            continue
        if benchmark is not None:
            bench = float(benchmark.iloc[exit_] / benchmark.iloc[entry] - 1.0)
            bench_path = benchmark.iloc[entry : exit_ + 1].to_numpy() / benchmark.iloc[entry] - 1.0
        else:
            bench = float(pool.mean())
            bench_path = _mean_path(close, list(pool.index), entry, exit_)
        out.append(
            {
                "date": close.index[t],
                "entry": close.index[entry],
                "exit": close.index[exit_],
                "size": int(len(group)),
                "group_return": float(group.mean()),
                "benchmark_return": bench,
                "excess": float(group.mean()) - bench,
                "members": list(group.index),
                # Every eligible stock's return over the same hold, for the random-group baseline.
                "pool": pool.to_numpy(),
                # Group minus benchmark, day by day from entry (0) to exit (hold), for the average-path chart.
                "excess_path": _mean_path(close, list(group.index), entry, exit_) - bench_path,
            }
        )
    return out


def _mean_path(close: pd.DataFrame, symbols: List[str], entry: int, exit_: int) -> np.ndarray:
    """Equal-weight cumulative return from the entry close, each day of the hold. A stock that stops trading stays flat."""
    path = close.iloc[entry : exit_ + 1][symbols].ffill()
    return (path / path.iloc[0] - 1.0).mean(axis=1).to_numpy()


def today(close: pd.DataFrame, volume: pd.DataFrame, lookback: int = LOOKBACKS[0]) -> pd.DataFrame:
    """The latest row's losers with their group, slowest slide first. Uses the last close only."""
    frame = formation(close, volume, len(close) - 1, lookback)
    groups = split_groups(frame)
    if not groups["all"]:
        return pd.DataFrame(columns=["past_return", "id", "price", "dollar_volume", "group"])
    rows = frame.loc[groups["all"]].copy()
    rows["group"] = ["slow" if s in set(groups["slow"]) else "sudden" for s in rows.index]
    return rows.sort_values(["id", "past_return"])


# ---------------------------------------------------------------- results after costs and honesty checks

IN_SAMPLE_SHARE = 0.7  # oldest 70% of periods; the newest 30% judge
MIN_OOS_PERIODS = 20  # fewer independent months than this on the newest data: too early to tell
RANDOM_DRAWS = 1000
BEAT_RANDOM = 0.95
TODAY_LIMIT = 200
# The hypothesis we set before looking: 3-month slow slides. The other five versions are shown for comparison.
PRIMARY = Variant(63, "slow")


@dataclass(frozen=True)
class Costs:
    """Hedged paper-short costs: the stock's round trip, SPY's round trip, and the yearly borrow fee."""

    stock_bps: float = 10.0
    hedge_bps: float = 2.0
    borrow_pct_year: float = 0.5

    def per_period(self, hold: int = HOLD_DAYS) -> float:
        """Cost of one hedged short held `hold` trading days, as a fraction."""
        return (self.stock_bps + self.hedge_bps) / 1e4 + self.borrow_pct_year / 100 * hold / 252


def short_net(excess: float, hold: int = HOLD_DAYS, costs: Costs = Costs()) -> float:
    """Short the group and buy the benchmark: you make what the group lost against it, minus costs."""
    return -excess - costs.per_period(hold)


def split_periods(rows: List[Dict], share: float = IN_SAMPLE_SHARE):
    """Oldest `share` of periods first, newest after. Periods are already in date order."""
    cut = int(round(len(rows) * share))
    return rows[:cut], rows[cut:]


def p_value_greater(values: List[float]) -> Optional[float]:
    """One-sided t-test that the average is above zero. None when there's nothing to test."""
    arr = np.asarray(values, float)
    if arr.size < 2 or float(arr.std(ddof=1)) == 0.0:
        return None
    return float(stats.ttest_1samp(arr, 0.0, alternative="greater").pvalue)


def random_beat_share(
    rows: List[Dict], hold: int = HOLD_DAYS, costs: Costs = Costs(), draws: int = RANDOM_DRAWS, seed: int = 0
) -> Optional[float]:
    """
    Share of random strategies the real one beats. Each draw picks a random group of the same size from the same
    eligible stocks in every period and pays the same costs. Seeded, so the same data gives the same answer.
    """
    if not rows:
        return None
    rng = np.random.default_rng(seed)
    actual = float(np.mean([short_net(r["excess"], hold, costs) for r in rows]))
    random_means = np.empty(draws)
    for d in range(draws):
        nets = []
        for r in rows:
            pool = r["pool"]
            pick = rng.choice(pool.size, size=min(r["size"], pool.size), replace=False)
            nets.append(-(float(pool[pick].mean()) - r["benchmark_return"]) - costs.per_period(hold))
        random_means[d] = np.mean(nets)
    return float((random_means < actual).mean())


def _pct(value: Optional[float], digits: int = 4) -> Optional[float]:
    return None if value is None or not np.isfinite(value) else round(float(value) * 100, digits)


def summarize(rows: List[Dict], hold: int = HOLD_DAYS, costs: Costs = Costs()) -> Dict:
    """Net per period for the hedged paper-short, with a 95% interval, plus the avoid-list view (no costs)."""
    net = [short_net(r["excess"], hold, costs) * 100 for r in rows]
    ci = mean_ci(net)
    return {
        "periods": ci["trades"],
        "mean_pct": ci["mean_pct"],
        "low_pct": ci["low_pct"],
        "high_pct": ci["high_pct"],
        "win_rate": ci["win_rate"],
        # How far the group fell behind the benchmark on average: what skipping it saved you, before any cost.
        "avoided_pct": _pct(-float(np.mean([r["excess"] for r in rows]))) if rows else None,
        "avg_size": round(float(np.mean([r["size"] for r in rows])), 1) if rows else None,
        "start": rows[0]["date"].date().isoformat() if rows else None,
        "end": rows[-1]["exit"].date().isoformat() if rows else None,
    }


def evaluate(rows: List[Dict], variant: Variant, hold: int = HOLD_DAYS, costs: Costs = Costs(), seed: int = 0) -> Dict:
    ins, oos = split_periods(rows)
    oos_net = [short_net(r["excess"], hold, costs) for r in oos]
    mean_path, low, high = path_band([r["excess_path"] for r in oos]) if oos else (None, None, None)
    return {
        "key": variant.key,
        "lookback_days": variant.lookback,
        "group": variant.group,
        "primary": variant == PRIMARY,
        "in_sample": summarize(ins, hold, costs),
        "out_of_sample": {
            **summarize(oos, hold, costs),
            "p_value": p_value_greater(oos_net),
            "beats_random": random_beat_share(oos, hold, costs, seed=seed),
        },
        # Average group-minus-benchmark path on the newest periods, day 0 = entry, with its 95% band.
        "path": [
            {
                "day": i,
                "excess_pct": _pct(mean_path[i]),
                "low_pct": _pct(low[i]) if low is not None else None,
                "high_pct": _pct(high[i]) if high is not None else None,
            }
            for i in range(len(mean_path))
        ]
        if mean_path is not None
        else [],
        "series": [
            {
                "date": r["date"].date().isoformat(),
                "net_pct": _pct(short_net(r["excess"], hold, costs)),
                "size": r["size"],
                "out_of_sample": i >= len(ins),
            }
            for i, r in enumerate(rows)
        ],
    }


def verdict(result: Dict, fdr: Optional[Dict]) -> Dict:
    """
    Too early to tell, Not significant after costs, or Paper test only. Checks run in that order, and only a
    version that clears every one is "Paper test only".
    """
    oos, ins = result["out_of_sample"], result["in_sample"]
    if oos["periods"] < MIN_OOS_PERIODS:
        return {
            "state": "too_early",
            "reasons": [f"Only {oos['periods']} independent months on the newest data. We need at least {MIN_OOS_PERIODS}."],
        }
    reasons = []
    if oos["mean_pct"] is None or oos["mean_pct"] <= 0:
        reasons.append(f"After costs, the average month on the newest data was {oos['mean_pct']:+.2f}%.")
    elif oos["low_pct"] is None or oos["low_pct"] <= 0:
        reasons.append(
            f"The 95% interval ({oos['low_pct']:+.2f}% to {oos['high_pct']:+.2f}%) includes zero, "
            "so the average could be luck."
        )
    if ins["mean_pct"] is not None and oos["mean_pct"] is not None and ins["mean_pct"] <= 0 < oos["mean_pct"]:
        reasons.append("It lost money on the older months, so the newest result isn't steady.")
    if oos["beats_random"] is None or oos["beats_random"] < BEAT_RANDOM:
        share = 0 if oos["beats_random"] is None else round(oos["beats_random"] * 100)
        reasons.append(f"It beat {share}% of random groups of the same size. We need {round(BEAT_RANDOM * 100)}%.")
    if fdr is None or not fdr["passes"]:
        reasons.append(f"It doesn't pass after we correct for the {len(VARIANTS)} versions we tested.")
    return {"state": "not_significant" if reasons else "paper_test", "reasons": reasons}


def run(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    spy: Optional[pd.Series],
    costs: Costs = Costs(),
    hold: int = HOLD_DAYS,
    seed: int = 0,
) -> Dict:
    """Every version, its verdict after the correction across versions, and today's list. Pure: no I/O."""
    results = [evaluate(periods(close, volume, v, spy, hold), v, hold, costs, seed) for v in VARIANTS]
    corrected = bh_adjust([r["out_of_sample"]["p_value"] for r in results])
    for r, fdr in zip(results, corrected):
        r["fdr"] = {**fdr, "q": FDR_Q, "versions": len(VARIANTS)} if fdr else None
        r["verdict"] = verdict(r, r["fdr"])
    rows = today(close, volume, PRIMARY.lookback).head(TODAY_LIMIT)
    return {
        "status": "ok",
        "price_date": close.index[-1].date().isoformat(),
        "history_start": close.index[0].date().isoformat(),
        "symbols": int(close.notna().any().sum()),
        "benchmark": "SPY" if spy is not None else "average stock",
        "rules": {
            "lookbacks": list(LOOKBACKS),
            "hold_days": hold,
            "delay_days": DELAY_DAYS,
            "loser_share": LOSER_SHARE,
            "min_price": MIN_PRICE,
            "min_dollar_volume": MIN_DOLLAR_VOLUME,
            "in_sample_share": IN_SAMPLE_SHARE,
            "min_oos_periods": MIN_OOS_PERIODS,
            "random_draws": RANDOM_DRAWS,
        },
        "costs": {
            "stock_bps": costs.stock_bps,
            "hedge_bps": costs.hedge_bps,
            "borrow_pct_year": costs.borrow_pct_year,
            "per_period_pct": _pct(costs.per_period(hold)),
        },
        "primary": PRIMARY.key,
        "variants": results,
        "today": [
            {
                "ticker": t,
                "group": row["group"],
                "past_return_pct": _pct(row["past_return"]),
                "id": round(float(row["id"]), 4),
                "price": round(float(row["price"]), 2),
                "dollar_volume": round(float(row["dollar_volume"])),
            }
            for t, row in rows.iterrows()
        ],
    }


def ticker_status(payload: Optional[Dict], ticker: str) -> Dict:
    """Is this stock in today's list, and in which group? Works on a stored payload."""
    if not payload or payload.get("status") != "ok":
        return {"status": "not_run", "ticker": ticker}
    for row in payload["today"]:
        if row["ticker"] == ticker:
            return {"status": "ok", "ticker": ticker, "listed": True, **row, "price_date": payload["price_date"]}
    return {"status": "ok", "ticker": ticker, "listed": False, "price_date": payload["price_date"]}
