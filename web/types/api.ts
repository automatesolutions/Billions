/** Shapes returned by the BILLIONS API. */

export const STRATEGIES = ['scalp', 'swing', 'longterm'] as const;
export type Strategy = (typeof STRATEGIES)[number];

export type Direction = 'up' | 'down' | 'mixed' | 'neutral';

export interface MarketState {
  is_open: boolean;
  state: 'open' | 'pre_market' | 'after_hours' | 'weekend' | 'holiday';
  next_open: string | null;
  next_close: string | null;
  last_close: string;
}

export interface RefreshStatus {
  is_running: boolean;
  last_success: string | null;
  last_attempt: string | null;
  last_error: { at: string; message: string } | null;
}

export interface ScatterPoint {
  symbol: string;
  x: number;
  y: number;
  z_x: number;
  z_y: number;
  is_outlier: boolean;
}

export interface RankedOutlier {
  rank: number;
  symbol: string;
  score: number;
  direction: Exclude<Direction, 'neutral'>;
  reason: string;
  x: number;
  y: number;
  z_x: number;
  z_y: number;
}

export interface OutliersResponse {
  strategy: Strategy;
  x_label: string;
  y_label: string;
  x_days: number;
  y_days: number;
  min_dollar_volume: number;
  z_threshold: number;
  as_of: string | null;
  computed_at: string | null;
  market: MarketState;
  refresh: RefreshStatus;
  universe_count: number;
  outlier_count: number;
  outliers: RankedOutlier[];
  points: ScatterPoint[];
}

// ---------------------------------------------------------------- analysis

export interface PricePoint {
  date: string;
  close: number;
}

export interface RiskContext {
  annual_volatility: number;
  max_drawdown: number;
  worst_day: { date: string; return: number };
  sharpe: number | null;
  total_return: number;
  days: number;
}

export interface ModelRow {
  model: 'ar1' | 'xgboost' | 'online' | 'stacked';
  hit_rate: number | null;
  expected_value: number | null;
  sharpe: number | null;
  total_log_return: number | null;
  n: number;
}

export interface WalkForward {
  scheme: 'expanding' | 'rolling';
  folds: { start: string; train_days: number; test_days: number; hit_rate: number | null }[];
  fold_count: number;
  n: number;
  hit_rate: number | null;
  sharpe: number | null;
  expected_value: number | null;
}

interface AnalysisBase {
  ticker: string;
  price: number;
  as_of: string;
  session_close: string;
  history: PricePoint[];
  default_cost_bps: number;
  generated_at: string;
}

export interface AnalysisInsufficient extends AnalysisBase {
  status: 'insufficient_history';
  message: string;
  needed_days: number;
  history_days: number;
  risk: RiskContext | null;
}

export interface AnalysisOk extends AnalysisBase {
  status: 'ok';
  history_days: number;
  horizon_days: number;
  signal: {
    strength: number;
    direction: 'up' | 'down' | 'neutral';
    label: 'weak' | 'moderate' | 'strong';
    daily_volatility: number;
    forecast_log_return: number | null;
    forecast_for: string | null;
    regime: { regime: 'mean_reversion' | 'momentum'; w: number; t_stat: number | null; significant: boolean };
  };
  forecast: { for_date: string | null; expected_price: number | null; low: number; high: number; band: string };
  edge: {
    n: number;
    win_rate: number | null;
    avg_win: number;
    avg_loss: number;
    expected_value: number | null;
    sharpe: number | null;
    total_log_return: number | null;
    sample: 'out_of_sample';
    equity: number[];
    hold_equity: number[];
    drawdown: number[];
    max_drawdown: number;
    dates: string[];
  };
  in_sample: { hit_rate: number | null; sharpe: number | null; expected_value: number | null; n: number; sample: 'in_sample' };
  risk: RiskContext;
  models: ModelRow[];
  meta_weights: Record<'ar1' | 'xgboost' | 'online', number>;
  meta_bias: number;
  validation: {
    split: { train_days: number; test_days: number; train_start: string; test_start: string; test_end: string; shuffled: false };
    walk_forward: WalkForward[];
    random_baseline: RandomBaseline & { beats_random: boolean };
  };
  cost_check: {
    round_trip_cost_bps: number;
    expected_move_bps: number;
    latest_move_bps: number;
    expected_value_bps: number;
    covers_cost: boolean;
  };
  caveats: string[];
}

export type AnalysisResponse = AnalysisOk | AnalysisInsufficient;

/** Live best bid and ask (top of book) for one ticker. */
export interface QuoteOk {
  ticker: string;
  available: true;
  source: string;
  feed: string;
  market_open: boolean;
  bid: number;
  ask: number;
  bid_size: number;
  ask_size: number;
  mid: number;
  spread: number;
  spread_bps: number;
  /** (bid size − ask size) / (bid size + ask size), from −1 to +1. */
  imbalance: number | null;
  /** Size-weighted mid-price. */
  microprice: number | null;
  quoted_at: string | null;
  age_seconds: number | null;
}

export interface QuoteUnavailable {
  ticker: string;
  available: false;
  reason: string;
  source?: string;
  feed?: string;
  market_open?: boolean;
}

export type QuoteResponse = QuoteOk | QuoteUnavailable;

// ---------------------------------------------------------------- quant page

export interface RandomBaseline {
  draws: number;
  random_mean: number;
  random_p95: number;
  model_total: number;
  excess_vs_random_mean: number;
  percentile: number;
  p_value: number;
}

export const QUANT_INTERVALS = ['1m', '1h', '4h', '1d'] as const;
export type QuantInterval = (typeof QUANT_INTERVALS)[number];

export interface QuantGate {
  id: 'same_session' | 'beats_random' | 'walk_forward' | 'after_costs' | 'after_costs_late' | 'live_record' | 'strength';
  label: string;
  passed: boolean;
  detail: string;
}

export type QuantOrder =
  | 'buy'
  | 'sell_short'
  | 'hold_flat'
  | 'hold_long'
  | 'hold_short'
  | 'sell'
  | 'buy_to_cover'
  | 'reverse_to_short'
  | 'reverse_to_long';

export interface QuantAction {
  action: 'long' | 'short' | 'flat';
  model_direction: 'long' | 'short' | 'neutral';
  /** Share of the maximum position, −1 (full short) to +1 (full long). 0 when a gate fails. */
  position: number;
  strength: number;
  forecast_log_return: number;
  forecast_bps: number;
  expected_price: number;
  for_bar: string;
  gates: QuantGate[];
  /** The order that moves the guide from the position it held over the last bar to `position`. */
  instruction: { code: QuantOrder; headline: string; sentence: string; previous_position: number; change: number };
}

export interface QuantWalk {
  scheme: 'expanding' | 'rolling';
  fold_count: number;
  n: number;
  hit_rate: number | null;
  sharpe: number | null;
  expected_value: number | null;
}

export interface QuantSignalRow {
  bar_time: string;
  target_time: string;
  action: 'long' | 'short' | 'flat';
  position: number;
  instruction: QuantOrder;
  forecast_bps: number;
  realized_bps: number | null;
  correct: boolean | null;
  status: 'open' | 'scored' | 'void';
}

export type QuantVerdict = 'too_early' | 'in_line' | 'underperforming' | 'outperforming';

export interface QuantBase {
  ticker: string;
  interval: QuantInterval;
  interval_label: string;
  price: number;
  last_bar: string;
  next_bar: string;
  next_update_at: string;
  /** When the last bar became final: the start of the wait for the next one. */
  last_update_at: string;
  market: MarketState;
  watching: boolean;
  generated_at: string;
}

export interface QuantInsufficient extends QuantBase {
  status: 'insufficient_history';
  message: string;
  needed_bars: number;
}

export interface QuantOk extends QuantBase {
  status: 'ok';
  bars: number;
  cost: { bps: number; source: 'live_spread' | 'default' };
  action: QuantAction;
  explain: {
    features: Record<'lag_1' | 'lag_2' | 'lag_3' | 'lag_5' | 'ma_5' | 'ma_20' | 'dir_1' | 'dirma_5' | 'dirma_20', number>;
    slot: number | null;
    base: { ar1: number; xgboost: number; online: number };
    meta_weights: { ar1: number; xgboost: number; online: number };
    meta_bias: number;
    ar1: { w: number; b: number };
    forecast: number;
    bar_volatility: number;
    strength_scale: number;
    neutral_band: number;
    slot_minutes: number | null;
    flat_overnight: boolean;
  };
  backtest: {
    split: { train_bars: number; test_bars: number; train_start: string; test_start: string; test_end: string; shuffled: false };
    models: ModelRow[];
    hit_rate: number;
    gross: { n: number; win_rate: number; expected_value: number | null; sharpe: number | null; total_log_return: number | null };
    net: {
      n: number;
      win_rate: number;
      avg_win: number;
      avg_loss: number;
      expected_value: number | null;
      sharpe: number | null;
      total_log_return: number | null;
      cost_bps: number;
      avg_turnover: number;
      equity: number[];
      hold_equity: number[];
      drawdown: number[];
      max_drawdown: number;
      dates: string[];
      expected_move_bps: number;
      /** The same sized strategy acting on each signal one bar late, as you would in practice. */
      one_bar_late: { expected_value: number | null; sharpe: number | null };
    };
    walk_forward: QuantWalk[];
    random_baseline: RandomBaseline & { beats_random: boolean };
    regime: { regime: 'momentum' | 'mean_reversion'; w: number; t_stat: number; significant: boolean };
    periods_per_year: number;
  };
  live: {
    verdict: QuantVerdict;
    min_signals: number;
    recorded: number;
    scored: number;
    pending: number;
    model: { hit_rate: number | null; expected_value: number | null; total_log_return: number | null; hit_rate_z: number | null };
    action: { expected_value: number | null; total_log_return: number | null; equity: number[]; dates: string[]; trades: number };
    backtest: { hit_rate: number; expected_value: number | null; hit_rate_band: [number, number] | null; expected_value_band: [number, number] | null };
    random_baseline: RandomBaseline | null;
    recent: QuantSignalRow[];
  };
  caveats: string[];
}

export type QuantResponse = QuantOk | QuantInsufficient;

// ---------------------------------------------------------------- paper bot

export type BotStrategyName = 'ma_crossover' | 'lead_lag';

export interface MACrossoverSettings {
  tickers: string[];
  short_window: number;
  long_window: number;
  timespan: 'day' | 'minute';
  poll_seconds: number;
}

export interface LeadLagSettings {
  leader: string;
  followers: string[];
  threshold_pct: number;
  lookback_seconds: number;
  max_wait_seconds: number;
  follower_max_move_pct: number;
  take_profit_pct: number;
  stop_loss_pct: number;
  cooldown_seconds: number;
  stale_seconds: number;
  allow_short: boolean;
  source: 'alpaca' | 'polygon';
}

export interface RiskSettings {
  max_position_dollars: number;
  max_orders_per_day: number;
}

export interface BotStartRequest {
  strategy: BotStrategyName;
  ma_crossover?: MACrossoverSettings;
  lead_lag?: LeadLagSettings;
  risk: RiskSettings;
}

export interface BotInfo {
  enabled: boolean;
  token_required: boolean;
  paper_url: string;
  paper_url_ok: boolean;
  alpaca_configured: boolean;
  polygon_configured: boolean;
  polygon_realtime: boolean;
}

export interface BotDecision {
  id: number;
  at: string;
  strategy: string | null;
  symbol: string | null;
  action: string;
  status: 'placed' | 'blocked' | 'skipped' | 'held' | 'failed' | 'info';
  reason: string;
  price: number | null;
  qty: number | null;
  order_id: string | null;
  details: Record<string, unknown>;
}

export interface BotTradeTimings {
  leader_to_signal_ms: number | null;
  signal_to_submit_ms: number | null;
  submit_to_fill_ms: number | null;
  leader_to_fill_ms: number | null;
  slippage_pct: number | null;
}

export interface BotTrade {
  id: number;
  leader: string;
  follower: string;
  side: 'buy' | 'sell';
  qty: number;
  status: string;
  leader_move_pct: number;
  leader_move_at: string | null;
  leader_price: number;
  follower_price_at_signal: number;
  follower_move_pct: number;
  signal_at: string | null;
  entry_reason: string;
  entry_filled_at: string | null;
  entry_price: number | null;
  exit_reason: string | null;
  exit_filled_at: string | null;
  exit_price: number | null;
  pnl_pct: number | null;
  timings: BotTradeTimings;
}

export interface BotAccount {
  cash: number | null;
  equity: number | null;
  last_equity: number | null;
  buying_power: number | null;
  status: string | null;
}

export interface BotPosition {
  symbol: string;
  qty: number | null;
  side: string | null;
  avg_entry_price: number | null;
  current_price: number | null;
  market_value: number | null;
  unrealized_pl: number | null;
  unrealized_plpc: number | null;
}

export interface BotOrder {
  id: string;
  symbol: string;
  side: string;
  type: string | null;
  qty: number | null;
  filled_qty: number | null;
  filled_avg_price: number | null;
  status: string;
  submitted_at: string | null;
  filled_at: string | null;
}

export interface BotStatus {
  enabled: boolean;
  running: boolean;
  strategy: BotStrategyName | null;
  strategy_label: string | null;
  config: BotStartRequest | null;
  started_at: string | null;
  stopped_at: string | null;
  stopped_reason: string | null;
  last_error: string | null;
  market: MarketState;
  risk: RiskSettings & { orders_today: number; killed: boolean; kill_reason: string | null };
  stream: { source: string; connected: boolean; ticks?: number; last_error?: string | null } | null;
  caveats: string[];
  account: BotAccount | null;
  positions: BotPosition[];
  orders: BotOrder[];
  broker_error: string | null;
  decisions: BotDecision[];
  trades: BotTrade[];
  chart: BotChart[];
}

export interface BotChartBar {
  t: string;
  close: number | null;
  short: number | null;
  long: number | null;
}

/** One ticker's recent bars with both averages, every cross, and this run's orders (moving-average crossover only). */
export interface BotChart {
  symbol: string;
  timespan: 'day' | 'minute';
  short_window: number;
  long_window: number;
  bars: BotChartBar[];
  crosses: { t: string; direction: 'up' | 'down'; price: number | null }[];
  orders: { t: string | null; side: 'buy' | 'sell'; price: number | null; qty: number | null; at: string }[];
  gap: number | null;
}

// ---------------------------------------------------------------- lead-lag research

export type LeadLagConfidence = 'strong' | 'moderate' | 'weak' | 'not_enough_data';
export type LeadLagSource = 'polygon' | 'alpaca';

export interface AccuracyCount {
  accuracy: number | null;
  events: number;
}

export interface LeadLagGuideStats {
  trades: number;
  mean_pct: number | null;
  low_pct: number | null;
  high_pct: number | null;
  win_rate: number | null;
}

export interface LeadLagGuideSide {
  all: LeadLagGuideStats;
  out_of_sample: LeadLagGuideStats & {
    gross_mean_pct: number | null;
    exits: { take_profit: number; stop_loss: number; time: number };
  };
}

/** The bot's rules replayed on the research bars: one bar late, after the round-trip cost. */
export interface LeadLagGuide {
  rules: {
    threshold_pct: number;
    lookback_seconds: number;
    max_wait_seconds: number;
    cooldown_seconds: number;
    delay_seconds: number;
    follower_max_move_pct: number;
    take_profit_pct: number;
    stop_loss_pct: number;
  };
  cost: { bps: number; source: string };
  /** The follower's last close in the research data, for sizing only. */
  follower_price: number;
  price_date: string;
  long_only: LeadLagGuideSide;
  both_sides: LeadLagGuideSide;
}

/** Benjamini-Hochberg across the pairs stored for one run date. Absent for one-off analyses. */
export interface LeadLagFdr {
  q: number;
  q_value: number;
  passes: boolean;
  pairs_in_run: number;
}

export interface LeadLagResult {
  status: 'ok' | 'not_enough_data';
  message?: string;
  pair_key: string;
  leader: string;
  follower: string;
  source: LeadLagSource;
  resolution: 'second' | 'minute';
  bar_seconds: number;
  days: number;
  params: { threshold_pct: number; lookback_seconds: number; max_wait_seconds: number };
  lag_seconds: number | null;
  lead_strength: number | null;
  accuracy: number | null;
  events: number;
  hits: number;
  p_value: number | null;
  /** Out-of-sample only. Older stored rows get it rebuilt by the API. */
  oos_p_value?: number | null;
  /** Missing on rows stored before the guide existed. */
  guide?: LeadLagGuide | null;
  fdr?: LeadLagFdr | null;
  in_sample: AccuracyCount & { days: number };
  out_of_sample: AccuracyCount & { days: number; direction_held: boolean | null };
  avg_follower_move_pct: number | null;
  avg_lag_seconds: number | null;
  windows: Record<'5' | '20' | '60', AccuracyCount>;
  confidence: LeadLagConfidence;
  run_date?: string;
  last_updated?: string;
  details?: {
    xcorr: { lag_seconds: number; corr: number | null }[];
    /** Correlations inside ±noise_band are within noise. Missing on older rows. */
    noise_band?: number | null;
    /** follower_low and follower_high: 95% band for the average follower path. Missing on older rows. */
    event_path: { offset_seconds: number; leader_pct: number; follower_pct: number; follower_low?: number | null; follower_high?: number | null }[];
    /** The newest-days event with the median follower move. Missing on older rows. */
    example_event?: {
      time: string;
      leader_move_pct: number;
      follower_move_pct: number;
      points: { offset_seconds: number; leader_pct: number; follower_pct: number }[];
    } | null;
    lag_histogram: { lag_seconds: number; count: number }[];
    daily: { day: string; accuracy: number | null; events: number }[];
  };
}

export interface LeadLagPair {
  a: string;
  b: string;
  group?: string;
  why?: string;
}

export interface ScanEstimate {
  pairs: number;
  tickers: number;
  requests: number;
  cached_tickers: number;
  seconds: number;
  source: LeadLagSource;
  resolution: 'second' | 'minute';
}

export interface ScanStatus {
  id: string;
  state: 'running' | 'done' | 'failed';
  trigger: 'manual' | 'daily';
  started_at: string;
  finished_at: string | null;
  total_pairs: number;
  done_pairs: number;
  errors: string[];
  estimate: ScanEstimate;
}

// ---------------------------------------------------------------- slow bad news

export type SlowBadNewsGroup = 'slow' | 'sudden' | 'all';
export type SlowBadNewsState = 'too_early' | 'not_significant' | 'paper_test';

/** Hedged paper-short results for one set of months: short the group, buy the benchmark, after costs. */
export interface SlowBadNewsSummary {
  periods: number;
  /** Average net per month, in percent. */
  mean_pct: number | null;
  low_pct: number | null;
  high_pct: number | null;
  win_rate: number | null;
  /** How far the group fell behind the benchmark on average, before any cost: what skipping it saved you. */
  avoided_pct: number | null;
  avg_size: number | null;
  start: string | null;
  end: string | null;
}

export interface SlowBadNewsVariant {
  key: string;
  lookback_days: number;
  group: SlowBadNewsGroup;
  primary: boolean;
  in_sample: SlowBadNewsSummary;
  out_of_sample: SlowBadNewsSummary & { p_value: number | null; beats_random: number | null };
  /** Average group-minus-benchmark path on the newest months, day 0 = entry, with a 95% band. */
  path: { day: number; excess_pct: number | null; low_pct: number | null; high_pct: number | null }[];
  series: { date: string; net_pct: number | null; size: number; out_of_sample: boolean }[];
  fdr: { q_value: number; passes: boolean; q: number; versions: number } | null;
  verdict: { state: SlowBadNewsState; reasons: string[] };
}

export interface SlowBadNewsRow {
  ticker: string;
  group: 'slow' | 'sudden';
  past_return_pct: number;
  /** Information discreteness: share of up days minus share of down days for a loser. Lower is a steadier slide. */
  id: number;
  price: number;
  dollar_volume: number;
}

export interface SlowBadNewsOk {
  status: 'ok';
  price_date: string;
  history_start: string;
  symbols: number;
  benchmark: string;
  rules: {
    lookbacks: number[];
    hold_days: number;
    delay_days: number;
    loser_share: number;
    min_price: number;
    min_dollar_volume: number;
    in_sample_share: number;
    min_oos_periods: number;
    random_draws: number;
  };
  costs: { stock_bps: number; hedge_bps: number; borrow_pct_year: number; per_period_pct: number };
  primary: string;
  variants: SlowBadNewsVariant[];
  today: SlowBadNewsRow[];
  computed_at?: string | null;
}

export type SlowBadNewsResponse = SlowBadNewsOk | { status: 'not_run' };

export type SlowBadNewsStock =
  | { status: 'not_run'; ticker: string }
  | ({ status: 'ok'; ticker: string; listed: false; price_date: string })
  | (SlowBadNewsRow & { status: 'ok'; listed: true; price_date: string });
