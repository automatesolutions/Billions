"""
Slow bad news: download, store, and the weekly job. The math lives in slow_bad_news.py.

One run downloads daily closes for the NASDAQ universe plus SPY from Yahoo (free, about 10 batches of
400 symbols for 10 years), runs every version, and stores one row. The signal holds for a month,
so the job runs once a week after the close. Research only: nothing here trades.

Run once by hand (point DATABASE_URL at a copy, never data/billions.db):
    python -m api.services.slow_bad_news_research
"""

import logging
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Optional

from sqlalchemy.orm import Session

from api.config import settings
from api.database import SessionLocal, init_db
from api.models import SlowBadNewsRun
from api.services import market_calendar
from api.services import slow_bad_news as sbn
from api.services.outlier_engine import download_prices
from api.services.universe import fetch_universe

logger = logging.getLogger(__name__)

BENCHMARK = "SPY"
RUN_DELAY = timedelta(minutes=40)  # after the close, so Yahoo has the day's bar
RUN_EVERY_DAYS = 7
CHECK_EVERY_SECONDS = 900


def refresh(db: Session, years: Optional[int] = None) -> Dict:
    """Download, compute, and store one run. Returns the stored payload."""
    years = years or settings.SLOW_BAD_NEWS_YEARS
    symbols = [s for s in fetch_universe() if s != BENCHMARK]
    close, volume = download_prices(symbols + [BENCHMARK], period=f"{years}y")
    spy = close[BENCHMARK].ffill() if BENCHMARK in close else None
    close, volume = close.drop(columns=[BENCHMARK], errors="ignore"), volume.drop(columns=[BENCHMARK], errors="ignore")
    if spy is not None:
        keep = spy.notna()
        close, volume, spy = close[keep], volume[keep], spy[keep]
    payload = sbn.run(close, volume, spy)
    store(db, payload)
    return payload


def store(db: Session, payload: Dict) -> SlowBadNewsRun:
    primary = next(v for v in payload["variants"] if v["primary"])
    row = SlowBadNewsRun(
        price_date=date.fromisoformat(payload["price_date"]),
        verdict=primary["verdict"]["state"],
        payload=payload,
    )
    db.add(row)
    db.commit()
    return row


def latest(db: Session) -> Optional[Dict]:
    row = db.query(SlowBadNewsRun).order_by(SlowBadNewsRun.id.desc()).first()
    if row is None:
        return None
    return {**row.payload, "computed_at": row.computed_at.isoformat() if row.computed_at else None}


def last_price_date(db: Session) -> Optional[date]:
    return db.query(SlowBadNewsRun.price_date).order_by(SlowBadNewsRun.price_date.desc()).limit(1).scalar()


def run_due(now: datetime, last: Optional[date]) -> Optional[date]:
    """The trading day to run on, or None. After the close plus a delay, at most once every RUN_EVERY_DAYS."""
    local = now.astimezone(market_calendar.NEW_YORK)
    day = local.date()
    if not market_calendar.is_trading_day(day) or local < market_calendar.session_close(day) + RUN_DELAY:
        return None
    if last is not None and (day - last).days < RUN_EVERY_DAYS:
        return None
    return day


class WeeklyJob:
    def __init__(self, session_factory=SessionLocal):
        self._session_factory = session_factory
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.last_attempt: Optional[date] = None

    def run_if_due(self, now: Optional[datetime] = None) -> Optional[Dict]:
        now = now or datetime.now(timezone.utc)
        with self._session_factory() as db:
            stored = last_price_date(db)
            last = max(d for d in (stored, self.last_attempt) if d is not None) if (stored or self.last_attempt) else None
            day = run_due(now, last)
            if day is None or not self._lock.acquire(blocking=False):
                return None
            self.last_attempt = day  # one attempt per due day, even if it fails
            try:
                logger.info("Slow bad news run for %s", day)
                return refresh(db)
            finally:
                self._lock.release()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_if_due()
            except Exception:  # noqa: BLE001 - keep the scheduler alive
                logger.exception("Slow bad news run failed")
            self._stop.wait(CHECK_EVERY_SECONDS)

    def start(self) -> None:
        self._stop.clear()
        threading.Thread(target=self._loop, name="slow-bad-news", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


weekly = WeeklyJob()


def start_scheduler() -> None:
    weekly.start()


def stop_scheduler() -> None:
    weekly.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if "billions.db" in settings.DATABASE_URL:
        raise SystemExit("Point DATABASE_URL at a copy. This script never writes to data/billions.db.")
    init_db()
    with SessionLocal() as session:
        result = refresh(session)
    primary = next(v for v in result["variants"] if v["primary"])
    print("price date", result["price_date"], "symbols", result["symbols"], "primary", primary["verdict"])
