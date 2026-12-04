# Changelog

All notable changes to BILLIONS will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - paper bot and lead-lag research

### Changed: phone and tablet layout
- **Tab bar** at the bottom of the screen below 1024 px, with an icon and label for Outliers, Quant, Lead-lag, Bot, and Methods. The header nav shows from 1024 px up.
- **Shorter header** on phones: the logo mark and the ticker search share one row, so the header is 65 px instead of 185 px.
- **No sideways scrolling**: fixed the nav that ran past the screen edge, and the Bot page, which was 690 px wide on a 390 px phone. Forms now shrink to fit (`fieldset { min-width: 0 }`), and every grid that sets columns only on wide screens now has one column on phones.
- **Install bar** redesigned: one row with the logo, "BILLIONS app", an *Install* button, and close. It sits above the tab bar on a solid background.
- **iPhone safe areas**: the installed app keeps the header below the notch and the tab bar above the home indicator.
- Less padding in page heads on phones, two footer link columns side by side, and 48 px tap targets for the lead-lag suggestions.

### Added: install on iPhone and Android
- **Install bar** on phones: a slim bar at the bottom of every page. On Android Chrome, *Install app* opens the browser's install dialog. On iPhone, *How to install* opens the steps, because iOS doesn't let a website install itself. Closing the bar hides it on that device, and it never shows inside the installed app.
- **`/install` page** with numbered steps for iPhone (Safari, Share, Add to Home Screen) and Android (Chrome, menu, Install app), with your phone's steps first. Linked from the footer.
- The web app manifest now has an `id`, so the installed app keeps its identity if the start page changes.

### Added: slow bad news
- **Slow bad news** (`/quant/slow-bad-news`, `GET /api/v1/slow-bad-news`, `GET /api/v1/slow-bad-news/stock/{ticker}`): tests whether stocks that slide on many small down days keep falling behind SPY ("frog in the pan", Da, Gurun, and Warachka, 2014). It uses 10 years of free Yahoo daily closes for the NASDAQ universe.
  - The losers are the bottom 20% by 3- or 6-month return, screened at $3 and $15M a day. The information-discreteness "slide score" splits them into slow slides and sudden drops, which gives 6 versions. The main test is the 3-month slow slide, set before looking.
  - Entry is one day late, with a 21-day hold, and months never overlap. The test is a hedged paper-short after costs (10 bps stock, 2 bps SPY, 0.5% a year borrow), plus an avoid-list view before costs.
  - Checks: a 70/30 split by month, a 95% interval, a one-sided p-value, 1,000 random groups of the same size, a steady-result check on the older months, and Benjamini-Hochberg across the 6 versions (q = 0.10). Verdicts are *Too early to tell* (fewer than 20 newest months), *Not significant after costs*, or *Paper test only*, with plain reasons.
  - First real run: every version is *Not significant after costs*. Slow slides beat sudden drops, but the main test's interval includes zero and it lost money on the older months.
- **Page:** the main test's verdict and numbers with meanings, a table of all 6 versions, the average path after entry against the break-even line with a 95% band, every month after costs, and this week's list with slide scores.
- **Guide:** an avoid list by default, with the hedged paper-short opt-in. It says *Paper trades only*, warns that a short's loss has no cap, and has no Bot link.
- **Quant:** each `/quant/{TICKER}` page says whether the stock is on the slow-slide list, and `/quant` links to the new page.
- **Weekly job and storage:** a weekly job after the close plus 40 minutes, guarded by a lock (`SLOW_BAD_NEWS_SCHEDULER`, `SLOW_BAD_NEWS_YEARS`), and a new table `slow_bad_news_runs`. There's no endpoint that starts a download. The hand-run script refuses `data/billions.db`.
- **Methodology:** a new section "How slow bad news is tested", a limit on survivorship and borrow fees, and 12 new definitions.
- **Tests:** `api/tests/test_slow_bad_news.py`, `test_slow_bad_news_eval.py`, and `web/__tests__/slow-bad-news.test.tsx`. They include planted slides that pass, and noise, an edge smaller than the cost, and a short history, which fail with plain reasons. Totals: pytest 334, vitest 121.
- `HonestyBanner` takes an optional summary, so each strategy can word its verdict in its own terms.

### Added
- **Paper bot** (`/bot`, `/api/v1/bot/{info,strategies,status,start,stop,kill}`): runs a strategy against an Alpaca paper account only. `paper_broker.py` refuses any trading URL except `https://paper-api.alpaca.markets`, at start and before every request. Off unless `BOT_ENABLED=true`; `BOT_ADMIN_TOKEN` protects the endpoints with an `X-Bot-Token` header.
- **Strategies:** a pluggable interface, a moving-average crossover on Polygon bars, and lead-lag on a real-time trade stream (Alpaca IEX by default, Polygon only with `POLYGON_REALTIME=true`). Lead-lag has take profit, stop loss, a time exit, a cooldown, and a timing log (leader move, signal, order, fill, slippage) for every trade.
- **Risk limits:** dollars per position, orders per day (survives restarts), and a kill switch that blocks orders, stops the bot, cancels open orders, and optionally closes positions. Orders go out only while the market is open.
- **Lead-lag research** (`/lead-lag`, `/api/v1/lead-lag/...`): cross-correlation lead and lag, direction hit rate with sample counts, 5, 20, and 60-day windows, an out-of-sample check, and a binomial p-value. Scans with a time estimate, a watchlist, suggested candidate pairs, and a daily rescan after the close (`LEAD_LAG_SCHEDULER`).
- **Data clients:** `polygon.py` (5 requests a minute with a shared rate limiter and cache) and `alpaca_data.py` (historical minute bars).
- New tables `bot_decisions`, `bot_trades`, `lead_lag_results`, and `lead_lag_watch`. New dependency `websockets`.

### Added: clear signals
- **Meanings next to every number** (`web/lib/definitions.ts`, `Meaning`, `DefinitionList`): what each outlier, lead-lag, Quant, and analysis number means and doesn't mean, with a link to the methodology.
- **Lead-lag honesty checks** (`api/services/lead_lag.py`): out-of-sample binomial p-value, Benjamini-Hochberg correction across every pair in a run (q = 0.10, computed when results are read, so stored rows aren't rewritten), and a replay of the bot's rules with a one-bar entry delay and the round-trip cost (live IEX spread or 10 bps), reported as net per trade with a 95% interval and exit counts.
- **Verdict and paper-trade guide** (`web/lib/lead-lag.ts`, `web/components/lead-lag/guide-panel.tsx`): *Too early to tell*, *Not significant after costs*, or *Paper test only*, with plain reasons. Numbered steps use the bot's real rules, a whole-share position calculator, and the daily worst case. Every guide panel says it's for paper trades only. The Bot link carries every rule the guide shows and is off unless the verdict is *Paper test only* and the market is open. A pair analyzed on its own can't reach *Paper test only*.
- **Lead-lag charts:** correlation by lag with a noise band, a typical (median) event, and the average follower path with a 95% band and a break-even line for a one-bar-late entry. Old stored rows say "not computed" instead of guessing.
- **Quant:** a one-bar-late backtest and the gate "Profitable one bar late", a verdict banner, a shared position calculator, and a note that the Quant guide is manual with no Bot link.
- **Outliers:** a z-score meaning and a note that outliers have no tested entry or exit. There is no trade button.
- **Methodology:** new Quant and lead-lag sections, the verdict, and two new limits (outlier history and survivorship, IEX minute bars).
- Tests for each new pure function, including the cases where the honest answer is "no edge" or "too early": `api/tests/test_lead_lag_guide.py`, new Quant gate tests, and `web/__tests__/{definitions,guide,lead-lag-chart}.test.tsx`. Totals: pytest 300, vitest 90.

### Changed
- The disclaimer now reads "This tool never places real trades." CORS allows the `X-Bot-Token` header. API errors from validation (422) show their first message on the page.
- Lead-lag "Accuracy" is now **Direction hit rate**, and the table has an **After correction** column. The **Verdict** column, filter, and sort replace the *Strong* and *Moderate* confidence badges. The API still returns `confidence`.
- Quant needs **100** scored live signals, up from 20, before its live record can pass. Until then the action is flat and the verdict is *Too early to tell*.
- `GET /api/v1/lead-lag/pair/...` also returns the market state. The Bot page reads every lead-lag rule from its link and shows the paper caveat when opened from a guide.
- Chart axes now always cover the data, so lines no longer run past the chart edge.

## 2.0.0 "outliers only"

BILLIONS is a read-only market intelligence tool. It never places or routes trades. The Quant page records the positions its model would take, so they can be scored; it sends no orders.

### Added
- **Quant page** (`/quant`, `GET /api/v1/quant/{ticker}?interval=1m|1h|4h|1d`): the stacked model at a chosen bar interval, following `docs/quant_trading_comprehensive_guide.pdf`. Shows the action for the next bar (tanh-sized, flat unless five checks pass), a step-by-step worked calculation with the live numbers, the backtest after costs, and **Is it working?**: every signal is recorded when its bar closes, scored when the next bar closes, and compared with the range the backtest predicts. `POST/DELETE /api/v1/quant/{ticker}/watch` keeps recording a pair in the background. New tables `quant_signals` and `quant_watch`.
- **Live top-of-book quotes** (`GET /api/v1/quotes/{ticker}`): best bid and ask from Alpaca's free IEX feed when `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` are set. The Microstructure panel shows mid-price, size-weighted mid, spread and order-book imbalance, refreshing every 15 s while the market is open; the cost check can use the live spread. Without keys the panel stays "Not available".
- **Outliers page** (`/outliers/{scalp,swing,longterm}`): SVG scatter of every scanned stock, ranked outlier list with score, direction and a one-line reason, data-as-of time and NYSE market state, 5-minute auto-refresh.
- **Stock analysis** (`/analysis/{ticker}`, `GET /api/v1/analysis/{ticker}`): log-return features with a leakage guard, AR(1) regime, XGBoost, online Passive-Aggressive and a stacked model with non-negative weights; 75/25 time split, expanding and rolling walk-forward, random baseline; EV, Sharpe, drawdown, risk context, editable cost check; microstructure marked unavailable.
- **Methodology page**, 404, error and offline pages; PWA manifest, icons and offline service worker; Open Graph image and per-page metadata.
- **Design system** (`web/DESIGN.md`): Ferrari-based tokens in Tailwind v4 `@theme`, General Sans, Tabler icons, GSAP motion with reduced-motion support, measured WCAG AA contrast, copy rules.
- **Outlier engine**: free NASDAQ Trader universe, one bulk download for all strategies, liquidity screen, scheduled refresh with backoff, ranking and reasons.
- Rate limiting (per IP), JSON error responses, outlier read-model cache, per-session analysis cache with warm-up for top outliers.
- Tests: 70 backend (including the leakage proof and known-answer EV/Sharpe), 15 frontend unit, 6 Playwright E2E (desktop and phone). Lighthouse results in `docs/lighthouse/`.

### Removed
- Trading, HFT, Alpaca, portfolio, behavioral, capitulation and valuation features (frontend pages, API routers, services, C++ HFT engine and root scripts).
- Google OAuth, NextAuth, JWT and user/watchlist/alert models. The app is public with no accounts.
- News and hype detection, LSTM and Markov forecasts, the legacy Dash app (`funda/SPS.py`), standalone outlier scripts and committed data, model and media files.
- Stale docs (architecture flowcharts, plan, API test results, screenshots, FAQ, quickstart).

### Changed
- Backend is one package (`api/`). Outlier engine moved to `api/services/outlier_engine.py`.
- Configuration comes from environment variables (`CORS_ORIGINS`, `DATABASE_URL`). See `.env.example`.
- One command (`pnpm dev`) starts the backend and frontend together.
- Deploy configs: Railway and Render build `api/Dockerfile`; Vercel builds `web/`.
- One CI workflow (`.github/workflows/ci.yml`): backend, frontend and E2E jobs.
- API image uses `xgboost-cpu` (856 MB instead of 1.64 GB).
- New brand mark (Rosso Corsa square) replaces the gold coin logo.

### Security
- Next.js 15.5.27 and React 19.1.9 (patched for the December 2025 React Server Components vulnerability, CVE-2025-55182); vulnerable transitive packages pinned to fixed versions. `pnpm audit --prod` and `pip-audit` report no known vulnerabilities.
- Removed `create-env.bat`, which contained Alpaca API keys. Those keys must be revoked; they remain in git history.

## [1.0.0] - 2025-10-08

### Added
- Initial release of BILLIONS ML Prediction System
- LSTM-based stock price prediction with 30-day forecasts
- Enhanced feature engineering with 50+ technical indicators
- Multi-strategy outlier detection (Scalp, Swing, Long-term)
- Interactive Dash/Plotly dashboard
- Real-time data fetching from Yahoo Finance and Alpha Vantage
- SQLite database for performance metrics storage
- Institutional flow analysis
- Confidence scoring system
- Sector correlation analysis with SPY and sector ETFs
- Automated background data refresh
- Model diagnostics and feature importance analysis
- Comprehensive technical indicators:
  - Momentum: RSI, MACD, Stochastic, ROC
  - Trend: SMA, EMA, ADX, Parabolic SAR
  - Volatility: Bollinger Bands, ATR, Keltner Channels
  - Volume: OBV, Volume patterns, Accumulation/Distribution

### Core Modules
- `SPS.py` - Main dashboard application
- `train_lstm_model.py` - LSTM model training pipeline
- `enhanced_features.py` - Advanced feature engineering
- `outlier_engine.py` - Outlier detection engine
- `refresh_outliers.py` - Background data refresh
- `fine_tuning_strategy.py` - Strategy optimization
- `model_diagnostics.py` - Model analysis tools
- Database layer (`db/core.py`, `db/models.py`)
- Strategy modules (Scalp, Swing, Long-term)

### Documentation
- Comprehensive README.md with installation guide
- QUICKSTART.md for rapid setup
- SYSTEM_FLOWCHART.md with architecture diagrams
- CONTRIBUTING.md with contribution guidelines
- MIT License
- GitHub Actions CI/CD workflow

### Infrastructure
- SQLAlchemy-based database management
- PyTorch LSTM model architecture
- Multi-ticker data caching system
- Error handling and logging
- API rate limiting

## [0.9.0] - Development Phase

### Added
- Prototype LSTM models
- Basic technical indicators
- Initial outlier detection logic
- Database schema design
- Core prediction algorithms

### Changed
- Migrated from simple moving averages to enhanced features
- Improved model accuracy with additional layers
- Optimized data fetching and caching

### Fixed
- NaN value handling in feature engineering
- Database connection timeout issues
- Cache invalidation bugs

---

## Version History Legend

- **Added** - New features
- **Changed** - Changes in existing functionality
- **Deprecated** - Soon-to-be removed features
- **Removed** - Removed features
- **Fixed** - Bug fixes
- **Security** - Security vulnerability fixes

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to contribute to this changelog.

## Support

For questions or issues, please visit our [GitHub Issues](https://github.com/yourusername/Billions/issues).

---

*Keep building, keep improving! 🚀*

