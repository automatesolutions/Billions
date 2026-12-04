"""
Slow bad news endpoints: the latest weekly run, and one stock's place in today's list.
Research only: nothing here trades, and there's no endpoint that starts a download.
"""

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from api.database import get_db
from api.services import slow_bad_news as sbn
from api.services import slow_bad_news_research as research
from api.services.prices import normalize_ticker

router = APIRouter(prefix="/slow-bad-news", tags=["Slow bad news"])


@router.get("")
def get_latest(response: Response, db: Session = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    return research.latest(db) or {"status": "not_run"}


@router.get("/stock/{ticker}")
def get_stock(ticker: str, db: Session = Depends(get_db)):
    symbol = normalize_ticker(ticker)
    if symbol is None:
        raise HTTPException(status_code=422, detail="Use 1 to 10 letters, numbers, dots, or dashes.")
    return sbn.ticker_status(research.latest(db), symbol)
