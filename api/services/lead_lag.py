"""
Lead-lag research engine: does one instrument move first, and how reliably does the other follow?

Pure functions over two price series (no network), so the math can be tested on
synthetic data with a known, planted lead.

1. Cross-correlation: corr(leader return at t, follower return at t + k) for each
   lag k. If correlations at positive lags beat those at negative lags, A leads B.
   Returns never cross the overnight gap (each day is handled on its own).
2. Events: every time the leader moves at least `threshold_pct` over the lookback.
   A hit means the follower's move over the next `max_wait` has the same sign.
   Accuracy = hits / events. A coin flip scores about 50%. Events never overlap,
   so one big move counts once.
3. Out-of-sample: which ticker leads is decided on the older days only; accuracy is
   then measured on the newest days with that same orientation. A pattern that only
   holds in hindsight shows up as a gap between the two numbers.
4. Confidence combines accuracy, sample size, significance, and stability across
   the last 5, 20, and 60 trading days.
5. Guide trades: the paper bot's own rules replayed on the bars (skip if the follower
   already moved, enter one bar late, take profit, stop loss, time exit, cooldown),
   minus a round-trip cost. This is the number the execution guide trusts, not accuracy.
6. Across a scan, out-of-sample p-values get a Benjamini-Hochberg correction, so a
   pair that only looks significant because many pairs were tried does not pass.
"""

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from api.services.market_calendar import NEW_YORK

MIN_EVENTS = 30
MIN_OOS_EVENTS = 10
MIN_DAYS = 4
MIN_ROWS = 200
WINDOWS = (5, 20, 60)
OOS_FRACTION = 0.3
MAX_LAG_POINTS = 40  # cross-correlation points on each side
FFILL_LIMIT = 3  # bars a missing price may be carried forward within a day
DEFAULT_COST_BPS = 10.0  # round trip, same default as the Quant page
GUIDE_DELAY_BARS = 1  # you can't trade on the bar the research saw; the earliest fill is the next one
FDR_Q = 0.10  # Benjamini-Hochberg false discovery rate across the pairs in one run
MIN_GUIDE_TRADES = 30  # out-of-sample guide trades needed before the guide judges a pair


@dataclass(frozen=True)
class EngineParams:
    threshold_pct: float = 0.3
    lookback_seconds: float = 60
    max_wait_seconds: float = 300


@dataclass(frozen=True)
class GuideParams:
    """The paper bot's exit and filter rules (api/services/bot/lead_lag_strategy.py defaults)."""

    follower_max_move_pct: float = 0.1
    take_profit_pct: float = 0.3
    stop_loss_pct: float = 0.2


def bars_for(seconds: float, bar_seconds: int) -> int:
    return max(1, int(round(seconds / bar_seconds)))


def infer_bar_seconds(index: pd.DatetimeIndex) -> int:
    if len(index) < 3:
        return 60
    # total_seconds(), not asi8: pandas may store times in micro- or nanoseconds.
    diffs = pd.Series(index).diff().dt.total_seconds().to_numpy()[1:]
    diffs = diffs[(diffs > 0) & (diffs < 3600)]
    return max(1, int(round(float(np.median(diffs))))) if len(diffs) else 60


def align(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """Both closes on one time index, with a `day` column (New York date). Short gaps are carried forward within a day."""
    df = pd.concat({"a": a.astype(float), "b": b.astype(float)}, axis=1).sort_index()
    index = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    df["day"] = index.tz_convert(NEW_YORK).date
    df[["a", "b"]] = df.groupby("day")[["a", "b"]].ffill(limit=FFILL_LIMIT)
    df = df.dropna(subset=["a", "b"])
    return df[(df["a"] > 0) & (df["b"] > 0)]


def lag_grid(max_lag: int) -> List[int]:
    if max_lag <= MAX_LAG_POINTS:
        positive = list(range(1, max_lag + 1))
    else:
        positive = sorted({int(round(x)) for x in np.geomspace(1, max_lag, MAX_LAG_POINTS)})
    return [-k for k in reversed(positive)] + [0] + positive


def cross_correlation(df: pd.DataFrame, lags: List[int]) -> Dict[int, Optional[float]]:
    """{k: corr(a return at t, b return at t + k)}. Positive k with high correlation means a leads b."""
    if df.empty:
        return {k: None for k in lags}
    ra = np.log(df["a"]).groupby(df["day"]).diff()
    rb = np.log(df["b"]).groupby(df["day"]).diff()
    grouped = rb.groupby(df["day"])
    out = {}
    for k in lags:
        corr = ra.corr(grouped.shift(-k))
        out[k] = None if corr is None or not np.isfinite(corr) else float(corr)
    return out


def orientation(xcorr: Dict[int, Optional[float]]) -> Tuple[bool, float]:
    """(a leads, strength). Strength is mean correlation at positive lags minus mean at negative lags."""
    pos = [c for k, c in xcorr.items() if k > 0 and c is not None]
    neg = [c for k, c in xcorr.items() if k < 0 and c is not None]
    if not pos or not neg:
        return True, 0.0
    strength = float(np.mean(pos) - np.mean(neg))
    return strength >= 0, strength


def oriented(xcorr: Dict[int, Optional[float]], a_leads: bool) -> Dict[int, Optional[float]]:
    """Re-key so positive lags always mean "leader first, follower later"."""
    return dict(sorted(((k if a_leads else -k), c) for k, c in xcorr.items()))


def find_events(df: pd.DataFrame, leader: str, follower: str, lookback: int, wait: int, threshold_pct: float):
    """
    Non-overlapping leader moves and what the follower did next. Returns (events, average paths).
    Each event keeps its own direction-adjusted paths (`leader_path`, `follower_path`, percent from the event bar,
    from `lookback` bars before to `wait` bars after) for the uncertainty band and the example chart.
    """
    events = []
    width = lookback + wait + 1
    sum_leader = np.zeros(width)
    sum_follower = np.zeros(width)
    for day, group in df.groupby("day", sort=True):
        pl = group[leader].to_numpy()
        pf = group[follower].to_numpy()
        n = len(pl)
        if n < width:
            continue
        move = np.full(n, np.nan)
        move[lookback:] = pl[lookback:] / pl[:-lookback] - 1
        candidates = np.where(np.abs(move) * 100 >= threshold_pct)[0]
        next_ok = 0
        for i in candidates:
            if i < next_ok or i + wait >= n:
                continue
            sign = 1.0 if move[i] > 0 else -1.0
            leader_window = (pl[i - lookback : i + wait + 1] / pl[i] - 1) * sign * 100
            follower_window = (pf[i - lookback : i + wait + 1] / pf[i] - 1) * sign * 100
            path = (pf[i + 1 : i + wait + 1] / pf[i] - 1) * sign * 100
            final = float(path[-1])
            hit = final > 0
            lag = int(np.argmax(path >= final / 2)) + 1 if hit else None  # bars until half the move was in
            events.append(
                {
                    "day": day,
                    "time": group.index[i],
                    "leader_move_pct": float(move[i] * 100),
                    "follower_move_pct": final,
                    "hit": hit,
                    "lag_bars": lag,
                    "leader_path": leader_window,
                    "follower_path": follower_window,
                }
            )
            sum_leader += leader_window
            sum_follower += follower_window
            next_ok = i + wait
    count = max(len(events), 1)
    return events, (sum_leader / count, sum_follower / count)


def path_band(paths: List[np.ndarray], z: float = 1.96) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Average path with a 95% band for that average at each offset: mean ± z × sd / sqrt(n).
    The band is about the average, not single events. With fewer than 2 paths there is no band.
    """
    stack = np.vstack(paths)
    mean = stack.mean(axis=0)
    if len(paths) < 2:
        return mean, None, None
    half = z * stack.std(axis=0, ddof=1) / math.sqrt(len(paths))
    return mean, mean - half, mean + half


def median_event(events: List[Dict], days: set) -> Optional[Dict]:
    """The event with the median follower move among `days`: a typical event, not the best one."""
    pool = sorted((e for e in events if e["day"] in days), key=lambda e: (e["follower_move_pct"], e["time"]))
    return pool[(len(pool) - 1) // 2] if pool else None


def accuracy(events: List[Dict]) -> Dict:
    n = len(events)
    hits = sum(e["hit"] for e in events)
    return {"accuracy": hits / n if n else None, "events": n, "hits": hits}


def oos_p_value(hits: int, events: int) -> Optional[float]:
    """Chance of at least this many same-direction moves from a coin flip, on out-of-sample events only."""
    if not events:
        return None
    return float(binomtest(int(hits), int(events), 0.5, alternative="greater").pvalue)


def bh_adjust(p_values: List[Optional[float]], q: float = FDR_Q) -> List[Optional[Dict]]:
    """
    Benjamini-Hochberg across one run. Returns {q_value, passes} per input (None where p is None).
    A pair passes when its q-value is at most `q`: of all pairs that pass, at most about q are expected to be luck.
    """
    ranked = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    m = len(ranked)
    out: List[Optional[Dict]] = [None] * len(p_values)
    running = 1.0
    for rank in range(m, 0, -1):  # step-up: each q-value is the smallest p * m / k at or above its rank
        p, i = ranked[rank - 1]
        running = min(running, p * m / rank)
        out[i] = {"q_value": round(running, 6), "passes": running <= q}
    return out


def mean_ci(values: List[float]) -> Dict:
    """Mean with a normal 95% interval. With fewer than 2 values there is no interval."""
    n = len(values)
    if n == 0:
        return {"trades": 0, "mean_pct": None, "low_pct": None, "high_pct": None, "win_rate": None}
    arr = np.asarray(values, float)
    mean = float(arr.mean())
    half = 1.96 * float(arr.std(ddof=1)) / math.sqrt(n) if n >= 2 else None
    return {
        "trades": n,
        "mean_pct": _round(mean),
        "low_pct": _round(mean - half) if half is not None else None,
        "high_pct": _round(mean + half) if half is not None else None,
        "win_rate": _round(float((arr > 0).mean())),
    }


def simulate_guide_trades(
    df: pd.DataFrame,
    leader: str,
    follower: str,
    lookback: int,
    wait: int,
    threshold_pct: float,
    guide: GuideParams,
    cost_pct: float,
    allow_short: bool,
    cooldown: int,
    delay: int = GUIDE_DELAY_BARS,
) -> List[Dict]:
    """
    Replay the bot's rules on the bars. All moves in percent; `lookback`, `wait`, `cooldown`, `delay` in bars.

    - Signal: the leader moved at least `threshold_pct` over `lookback`.
    - Skip: the follower already moved `follower_max_move_pct` over the same lookback, or the move is down
      and shorting is off. A skip still starts the cooldown, as in the bot.
    - Entry at the close `delay` bars after the signal.
    - Exit at the first bar close that reaches take profit (counted at exactly the target, since the bot
      sells as soon as a trade crosses it) or the stop (counted at that close, which can be worse than the
      stop, as a real market exit can be), else at the time exit `wait` bars after entry.
    - Net = gross - round-trip cost. Signals too close to the session end to finish are dropped.
    """
    trades = []
    for day, group in df.groupby("day", sort=True):
        pl = group[leader].to_numpy()
        pf = group[follower].to_numpy()
        n = len(pl)
        if n <= lookback + delay + wait:
            continue
        move = np.full(n, np.nan)
        move[lookback:] = (pl[lookback:] / pl[:-lookback] - 1) * 100
        fmove = np.full(n, np.nan)
        fmove[lookback:] = (pf[lookback:] / pf[:-lookback] - 1) * 100
        next_ok = 0
        for i in np.where(np.abs(move) >= threshold_pct)[0]:
            if i < next_ok:
                continue
            entry = i + delay
            if entry + wait >= n:
                break
            next_ok = i + max(cooldown, 1)
            if abs(fmove[i]) >= guide.follower_max_move_pct:
                continue
            if move[i] < 0 and not allow_short:
                continue
            sign = 1.0 if move[i] > 0 else -1.0
            gross, exit_ = None, "time"
            for j in range(entry + 1, entry + wait + 1):
                r = (pf[j] / pf[entry] - 1) * sign * 100
                if r >= guide.take_profit_pct:
                    gross, exit_ = guide.take_profit_pct, "take_profit"
                    break
                if r <= -guide.stop_loss_pct:
                    gross, exit_ = r, "stop_loss"
                    break
            else:
                j = entry + wait
                gross = (pf[j] / pf[entry] - 1) * sign * 100
            trades.append(
                {
                    "day": day,
                    "side": "buy" if sign > 0 else "sell",
                    "gross_pct": float(gross),
                    "net_pct": float(gross - cost_pct),
                    "exit": exit_,
                }
            )
            next_ok = max(next_ok, j + 1)  # one position at a time
    return trades


def guide_summary(trades: List[Dict], oos_days: set) -> Dict:
    nets = [t["net_pct"] for t in trades]
    oos = [t["net_pct"] for t in trades if t["day"] in oos_days]
    gross = [t["gross_pct"] for t in trades if t["day"] in oos_days]
    oos_exits = [t["exit"] for t in trades if t["day"] in oos_days]
    exits = {k: oos_exits.count(k) for k in ("take_profit", "stop_loss", "time")}
    return {
        "all": mean_ci(nets),
        "out_of_sample": {**mean_ci(oos), "gross_mean_pct": _round(np.mean(gross)) if gross else None, "exits": exits},
    }


def confidence_label(
    full: Dict, is_: Dict, oos: Dict, windows: Dict, p_value: Optional[float], direction_held: Optional[bool]
) -> str:
    if full["events"] < MIN_EVENTS or oos["events"] < MIN_OOS_EVENTS:
        return "not_enough_data"
    accs = [w["accuracy"] for w in windows.values() if w["events"] >= 10 and w["accuracy"] is not None]
    stable = len(accs) >= 2 and max(accs) - min(accs) <= 0.10
    a, ia, oa = full["accuracy"], is_["accuracy"] or 0, oos["accuracy"]
    if direction_held is False:
        return "weak"
    if a >= 0.60 and ia >= 0.60 and oa >= 0.60 and full["events"] >= 100 and (p_value or 1) < 0.01 and stable:
        return "strong"
    if a >= 0.55 and oa >= 0.55 and (p_value or 1) < 0.05:
        return "moderate"
    return "weak"


def _round(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def analyze_pair(
    a_name: str,
    a: pd.Series,
    b_name: str,
    b: pd.Series,
    params: EngineParams = EngineParams(),
    bar_seconds: Optional[int] = None,
    oos_fraction: float = OOS_FRACTION,
    guide: GuideParams = GuideParams(),
    cost_for: Optional[Callable[[str], Dict]] = None,
) -> Dict:
    """
    Full analysis of one pair. Whichever way round you pass them, the result names the leader.
    `cost_for(follower)` returns {"bps", "source"} for the round-trip cost; the default is DEFAULT_COST_BPS.
    """
    df = align(a, b)
    bar_s = bar_seconds or infer_bar_seconds(df.index)
    days = sorted(set(df["day"]))
    pair_key = "|".join(sorted([a_name, b_name]))
    base = {
        "pair_key": pair_key,
        "leader": a_name,
        "follower": b_name,
        "bar_seconds": bar_s,
        "resolution": "second" if bar_s < 60 else "minute",
        "days": len(days),
        "params": asdict(params),
    }
    if len(days) < MIN_DAYS or len(df) < MIN_ROWS:
        return {
            **base,
            "status": "not_enough_data",
            "message": (
                f"Only {len(days)} trading days and {len(df)} shared bars. "
                f"Need at least {MIN_DAYS} days and {MIN_ROWS} bars."
            ),
            "confidence": "not_enough_data",
            "events": 0,
            "hits": 0,
            "accuracy": None,
            "lag_seconds": None,
            "lead_strength": None,
            "p_value": None,
            "oos_p_value": None,
            "guide": None,
            "in_sample": {"accuracy": None, "events": 0, "days": 0},
            "out_of_sample": {"accuracy": None, "events": 0, "days": 0, "direction_held": None},
            "avg_follower_move_pct": None,
            "avg_lag_seconds": None,
            "windows": {str(w): {"accuracy": None, "events": 0} for w in WINDOWS},
        }

    n_oos = max(1, int(round(len(days) * oos_fraction)))
    is_days, oos_days = set(days[:-n_oos]), set(days[-n_oos:])
    wait = bars_for(params.max_wait_seconds, bar_s)
    lookback = bars_for(params.lookback_seconds, bar_s)
    lags = lag_grid(wait)

    # Orientation comes from the older days only, so the out-of-sample test is honest.
    a_leads, strength = orientation(cross_correlation(df[df["day"].isin(is_days)], lags))
    oos_a_leads, _ = orientation(cross_correlation(df[df["day"].isin(oos_days)], lags))
    leader, follower = (a_name, b_name) if a_leads else (b_name, a_name)
    lcol, fcol = ("a", "b") if a_leads else ("b", "a")

    profile = oriented(cross_correlation(df, lags), a_leads)
    positive = {k: c for k, c in profile.items() if k > 0 and c is not None}
    # Only call it a lag if the peak clears the rough 95% noise band for a correlation, 2 / sqrt(N).
    noise_band = 2 / math.sqrt(max(len(df) - len(days), 1))
    best = max(positive, key=positive.get) if positive and max(positive.values()) > noise_band else None

    events, (leader_path, follower_path) = find_events(df, lcol, fcol, lookback, wait, params.threshold_pct)
    full = accuracy(events)
    is_ = accuracy([e for e in events if e["day"] in is_days])
    oos = accuracy([e for e in events if e["day"] in oos_days])
    p_value = binomtest(full["hits"], full["events"], 0.5, alternative="greater").pvalue if full["events"] else None
    windows = {}
    for w in WINDOWS:
        recent = set(days[-w:])
        stats = accuracy([e for e in events if e["day"] in recent])
        windows[str(w)] = {"accuracy": _round(stats["accuracy"]), "events": stats["events"]}

    if events:
        _, band_low, band_high = path_band([e["follower_path"] for e in events])
    else:
        band_low = band_high = None
    example = median_event(events, oos_days)
    lags_hit = [e["lag_bars"] for e in events if e["lag_bars"] is not None]
    histogram = pd.Series(lags_hit).value_counts().sort_index() if lags_hit else pd.Series(dtype=int)
    daily = []
    for day in days:
        stats = accuracy([e for e in events if e["day"] == day])
        daily.append({"day": day.isoformat(), "accuracy": _round(stats["accuracy"]), "events": stats["events"]})

    direction_held = oos_a_leads == a_leads
    cost = (cost_for or (lambda _: {"bps": DEFAULT_COST_BPS, "source": "default"}))(follower)
    cost_pct = cost["bps"] / 100
    cooldown = wait  # research events never overlap, so the bot's cooldown matches the time exit
    rules = {
        "threshold_pct": params.threshold_pct,
        "lookback_seconds": lookback * bar_s,
        "max_wait_seconds": wait * bar_s,
        "cooldown_seconds": cooldown * bar_s,
        "delay_seconds": GUIDE_DELAY_BARS * bar_s,
        **asdict(guide),
    }
    sides = {}
    for key, allow_short in (("long_only", False), ("both_sides", True)):
        trades = simulate_guide_trades(
            df, lcol, fcol, lookback, wait, params.threshold_pct, guide, cost_pct, allow_short, cooldown
        )
        sides[key] = guide_summary(trades, oos_days)
    return {
        **base,
        "status": "ok",
        "leader": leader,
        "follower": follower,
        "lag_seconds": best * bar_s if best else None,
        "lead_strength": _round(abs(strength)),
        "accuracy": _round(full["accuracy"]),
        "events": full["events"],
        "hits": full["hits"],
        "p_value": _round(p_value, 6),
        "oos_p_value": _round(oos_p_value(oos["hits"], oos["events"]), 6),
        "in_sample": {"accuracy": _round(is_["accuracy"]), "events": is_["events"], "days": len(is_days)},
        "out_of_sample": {
            "accuracy": _round(oos["accuracy"]),
            "events": oos["events"],
            "days": len(oos_days),
            "direction_held": direction_held,
        },
        "avg_follower_move_pct": _round(np.mean([e["follower_move_pct"] for e in events])) if events else None,
        "avg_lag_seconds": _round(np.mean(lags_hit) * bar_s, 1) if lags_hit else None,
        "windows": windows,
        "confidence": confidence_label(full, is_, oos, windows, p_value, direction_held),
        "guide": {
            "rules": rules,
            "cost": {"bps": cost["bps"], "source": cost["source"]},
            # For sizing only: the follower's last close in the research data, not a live price.
            "follower_price": _round(float(df[fcol].iloc[-1]), 4),
            "price_date": days[-1].isoformat(),
            **sides,
        },
        "details": {
            "xcorr": [{"lag_seconds": k * bar_s, "corr": _round(c)} for k, c in profile.items()],
            "noise_band": _round(noise_band),
            "event_path": [
                {
                    "offset_seconds": (i - lookback) * bar_s,
                    "leader_pct": _round(lp),
                    "follower_pct": _round(fp),
                    "follower_low": _round(band_low[i]) if band_low is not None else None,
                    "follower_high": _round(band_high[i]) if band_high is not None else None,
                }
                for i, (lp, fp) in enumerate(zip(leader_path, follower_path))
            ],
            # The typical newest-days event (median follower move), for the relationship chart.
            "example_event": {
                "time": example["time"].isoformat(),
                "leader_move_pct": _round(example["leader_move_pct"]),
                "follower_move_pct": _round(example["follower_move_pct"]),
                "points": [
                    {"offset_seconds": (i - lookback) * bar_s, "leader_pct": _round(lp), "follower_pct": _round(fp)}
                    for i, (lp, fp) in enumerate(zip(example["leader_path"], example["follower_path"]))
                ],
            }
            if example
            else None,
            "lag_histogram": [{"lag_seconds": int(k) * bar_s, "count": int(v)} for k, v in histogram.items()],
            "daily": daily,
        },
    }
