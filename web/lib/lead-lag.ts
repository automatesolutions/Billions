import { money, pct } from '@/lib/format';
import { dailyWorstCase, entriesPerDay, HONESTY, lossPerTrade, RISK_DEFAULTS, type HonestyState } from '@/lib/paper';
import type { LeadLagGuide, LeadLagGuideSide, LeadLagGuideStats, LeadLagResult } from '@/types/api';

export const NOT_COMPUTED = 'Not computed on this run';

/** Direction hit rate as "68% (412 events)". The count always travels with the percentage. */
export function accuracyText(accuracy: number | null | undefined, events: number): string {
  if (accuracy === null || accuracy === undefined || !Number.isFinite(accuracy) || events === 0) return `No events (${events})`;
  return `${Math.round(accuracy * 100)}% (${events.toLocaleString('en-US')} ${events === 1 ? 'event' : 'events'})`;
}

export function lagText(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return 'No clear lag';
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = seconds / 60;
  return `${Number.isInteger(minutes) ? minutes : minutes.toFixed(1)} min`;
}

// ---------------------------------------------------------------- execution guide

/** Every LeadLagParams field the bot uses, plus the risk limits. The guide shows these and the Bot link carries them. */
export interface BotSettings {
  leader: string;
  follower: string;
  threshold_pct: number;
  lookback_seconds: number;
  max_wait_seconds: number;
  follower_max_move_pct: number;
  take_profit_pct: number;
  stop_loss_pct: number;
  cooldown_seconds: number;
  allow_short: boolean;
  source: 'alpaca';
  max_position_dollars: number;
  max_orders_per_day: number;
}

/** Bot defaults for the rules the research doesn't set (api/services/bot/lead_lag_strategy.py). */
export const BOT_RULE_DEFAULTS = { follower_max_move_pct: 0.1, take_profit_pct: 0.3, stop_loss_pct: 0.2 } as const;
export const MIN_EVENTS = 30;
export const MIN_GUIDE_TRADES = 30;

/**
 * The settings the guide was tested with: the research's threshold, lookback, and max wait, the bot's exits,
 * and a cooldown equal to the max wait, since research events never overlap.
 */
export function guideSettings(
  r: Pick<LeadLagResult, 'leader' | 'follower' | 'params' | 'guide'>,
  options: { allowShort?: boolean; maxDollars?: number; maxOrders?: number } = {},
): BotSettings {
  const rules = r.guide?.rules;
  return {
    leader: r.leader,
    follower: r.follower,
    threshold_pct: rules?.threshold_pct ?? r.params.threshold_pct,
    lookback_seconds: rules?.lookback_seconds ?? r.params.lookback_seconds,
    max_wait_seconds: rules?.max_wait_seconds ?? r.params.max_wait_seconds,
    follower_max_move_pct: rules?.follower_max_move_pct ?? BOT_RULE_DEFAULTS.follower_max_move_pct,
    take_profit_pct: rules?.take_profit_pct ?? BOT_RULE_DEFAULTS.take_profit_pct,
    stop_loss_pct: rules?.stop_loss_pct ?? BOT_RULE_DEFAULTS.stop_loss_pct,
    cooldown_seconds: rules?.cooldown_seconds ?? r.params.max_wait_seconds,
    allow_short: options.allowShort ?? false,
    source: 'alpaca',
    max_position_dollars: options.maxDollars ?? RISK_DEFAULTS.max_position_dollars,
    max_orders_per_day: options.maxOrders ?? RISK_DEFAULTS.max_orders_per_day,
  };
}

/** Bot page link that fills in every setting the guide shows, so the bot runs the rules that were tested. */
export function botHref(s: BotSettings): string {
  const q = new URLSearchParams({
    strategy: 'lead_lag',
    from: 'lead-lag',
    leader: s.leader,
    followers: s.follower,
    threshold: String(s.threshold_pct),
    lookback: String(s.lookback_seconds),
    max_wait: String(s.max_wait_seconds),
    follower_max: String(s.follower_max_move_pct),
    take_profit: String(s.take_profit_pct),
    stop_loss: String(s.stop_loss_pct),
    cooldown: String(s.cooldown_seconds),
    allow_short: String(s.allow_short),
    source: s.source,
    max_dollars: String(s.max_position_dollars),
    max_orders: String(s.max_orders_per_day),
  });
  return `/bot?${q.toString()}`;
}

export interface LeadLagGuideVerdict {
  state: HonestyState;
  /** Why the pair is in this state, in plain words. Empty for "Paper test only". */
  reasons: string[];
  /** Conditions that block trading right now, even when the pair passes. */
  blockers: string[];
  /** True only when the state is "Paper test only" and nothing blocks it now. */
  canTrade: boolean;
  /** The out-of-sample guide trades that match the shorting choice. */
  stats: LeadLagGuideSide['out_of_sample'] | null;
}

/**
 * The guide's verdict. Checks run in order: "Too early to tell" first, then "Not significant after costs".
 * Only a pair that clears every check is "Paper test only".
 */
export function leadLagGuide(
  r: LeadLagResult,
  options: { marketOpen?: boolean | null; allowShort?: boolean } = {},
): LeadLagGuideVerdict {
  const side = options.allowShort ? r.guide?.both_sides : r.guide?.long_only;
  const stats = side?.out_of_sample ?? null;
  const blockers = options.marketOpen === false ? ["The market is closed. The bot only trades while it's open."] : [];
  const verdict = (state: HonestyState, reasons: string[]) => ({
    state,
    reasons,
    blockers,
    canTrade: state === 'paper_test' && blockers.length === 0,
    stats,
  });

  const early: string[] = [];
  if (r.status !== 'ok') early.push(r.message ?? "There isn't enough shared data for this pair yet.");
  else {
    if (r.events < MIN_EVENTS) early.push(`${r.leader} made only ${r.events} qualifying moves. We need at least ${MIN_EVENTS}.`);
    if (!r.guide) early.push('This result was stored before we added the cost check. Rescan the pair to compute it.');
    else if (!stats || stats.trades < MIN_GUIDE_TRADES)
      early.push(`Only ${stats?.trades ?? 0} paper trades on the newest days. We need at least ${MIN_GUIDE_TRADES} before we judge.`);
  }
  if (early.length) return verdict('too_early', early);

  const weak: string[] = [];
  if (r.out_of_sample.direction_held === false) weak.push('On the newest days the other ticker led, so the direction flipped.');
  if (r.lag_seconds === null) weak.push("There's no clear lag. The follower's moves don't line up after the leader's more than noise would.");
  else if (r.lag_seconds <= r.bar_seconds)
    weak.push(`The lag is one bar (${lagText(r.lag_seconds)}). Stale prices look the same, so this isn't proof of a lead you can trade.`);
  if (stats?.mean_pct != null && stats.mean_pct <= 0)
    weak.push(`Entering one bar late and paying ${costText(r.guide?.cost)}, the average trade on the newest days was ${pct(stats.mean_pct, 2)}.`);
  else if (stats?.low_pct == null || stats.low_pct <= 0)
    weak.push(`The 95% interval (${intervalText(stats)}) includes zero, so the average could be luck.`);
  if (!r.fdr)
    weak.push(
      r.run_date
        ? "The correction across pairs wasn't computed on this run."
        : "You analyzed this pair on its own, so we can't correct for the other pairs you tried. Add it to your watchlist to test it in the next scan.",
    );
  else if (!r.fdr.passes) weak.push(`It doesn't pass after we correct for the ${r.fdr.pairs_in_run} pairs tested in this run.`);
  if (weak.length) return verdict('not_significant', weak);

  return verdict('paper_test', []);
}

/** Badge and rank for each verdict in the results table. Replaces the old Strong and Moderate labels. */
export const VERDICT: Record<HonestyState, { label: string; rank: number; dot: 'up' | 'muted' | 'down' }> = {
  paper_test: { label: HONESTY.paper_test.label, rank: 2, dot: 'up' },
  not_significant: { label: HONESTY.not_significant.label, rank: 1, dot: 'down' },
  too_early: { label: HONESTY.too_early.label, rank: 0, dot: 'muted' },
};

/** The table's verdict: long only, as the guide starts, and without the market clock, which changes by the minute. */
export function verdictOf(r: LeadLagResult): HonestyState {
  return leadLagGuide(r).state;
}

/** A p-value as a chance: "0.82%", "Under 0.01%" ("under 0.01%" inside a sentence). */
export function chanceText(p: number | null | undefined, inSentence = false): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return NOT_COMPUTED;
  return p < 0.0001 ? `${inSentence ? 'under' : 'Under'} 0.01%` : `${(p * 100).toFixed(2)}%`;
}

/** Benjamini-Hochberg result. One-off analyses aren't part of a run, so there is nothing to correct against. */
export function fdrText(r: Pick<LeadLagResult, 'status' | 'fdr' | 'run_date'>): string {
  if (r.status !== 'ok') return 'Not tested';
  if (!r.fdr) return r.run_date ? NOT_COMPUTED : 'Not part of a scan run';
  const q = r.fdr.q_value < 0.001 ? 'under 0.001' : r.fdr.q_value.toFixed(3);
  const pairs = `${r.fdr.pairs_in_run} ${r.fdr.pairs_in_run === 1 ? 'pair' : 'pairs'}`;
  return `${r.fdr.passes ? 'Passes' : "Doesn't pass"} (q = ${q}, ${pairs} tested)`;
}

/** "+0.19% (139 trades)" for the guide's out-of-sample paper trades. */
export function netText(s: LeadLagGuideStats | null | undefined): string {
  if (!s) return NOT_COMPUTED;
  if (s.trades === 0 || s.mean_pct === null) return 'No trades (0)';
  return `${pct(s.mean_pct, 2)} (${s.trades.toLocaleString('en-US')} ${s.trades === 1 ? 'trade' : 'trades'})`;
}

/** "+0.18% to +0.20%" or a plain reason there is no interval. */
export function intervalText(s: LeadLagGuideStats | null | undefined): string {
  if (!s) return NOT_COMPUTED;
  if (s.low_pct === null || s.high_pct === null) return 'Too few trades';
  return `${pct(s.low_pct, 2)} to ${pct(s.high_pct, 2)}`;
}

export function costText(cost: LeadLagGuide['cost'] | null | undefined): string {
  if (!cost) return NOT_COMPUTED;
  return `${(cost.bps / 100).toFixed(2)}% (${cost.source === 'live_spread' ? 'live IEX spread' : 'default'})`;
}

export type SortKey = 'pair' | 'lag' | 'accuracy' | 'oos' | 'move' | 'fdr' | 'verdict' | 'updated';

export function sortValue(r: LeadLagResult, key: SortKey): number | string {
  switch (key) {
    case 'pair':
      return `${r.leader}/${r.follower}`;
    case 'lag':
      return r.lag_seconds ?? Number.POSITIVE_INFINITY;
    case 'accuracy':
      return r.accuracy ?? -1;
    case 'oos':
      return r.out_of_sample.accuracy ?? -1;
    case 'move':
      return r.avg_follower_move_pct ?? -1;
    case 'fdr':
      return r.fdr ? 1 - r.fdr.q_value : -1;
    case 'verdict': {
      // Verdict first, then the out-of-sample net per trade (one bar late, after costs). Net stays within ±999%.
      const net = r.guide?.long_only.out_of_sample.mean_pct;
      return VERDICT[verdictOf(r)].rank * 10000 + (net == null ? -9999 : Math.max(-999, Math.min(999, net)));
    }
    case 'updated':
      return r.run_date ?? '';
  }
}

export function sortResults(rows: LeadLagResult[], key: SortKey, descending: boolean): LeadLagResult[] {
  return [...rows].sort((a, b) => {
    const va = sortValue(a, key);
    const vb = sortValue(b, key);
    const order = va < vb ? -1 : va > vb ? 1 : 0;
    return descending ? -order : order;
  });
}

export interface GuideStep {
  title: string;
  lines: string[];
}

/**
 * The numbered paper-trade steps. Every value comes from `settings`, the same object the Bot link carries,
 * so the page and the bot can't disagree. `positionDollars` is the size from the calculator.
 */
export function guideSteps(
  r: Pick<LeadLagResult, 'leader' | 'follower' | 'guide'>,
  s: BotSettings,
  positionDollars: number,
): GuideStep[] {
  const { leader, follower } = r;
  const side = s.allow_short ? r.guide?.both_sides : r.guide?.long_only;
  const oos = side?.out_of_sample;
  const costPct = (r.guide?.cost.bps ?? 0) / 100;
  const delay = r.guide?.rules.delay_seconds ?? 60;
  const entries = entriesPerDay(s.max_orders_per_day);

  const costs = [`Assumed round-trip cost: ${costText(r.guide?.cost)}.`];
  if (!oos || oos.trades === 0 || oos.mean_pct === null) costs.push(`Net result: ${NOT_COMPUTED.toLowerCase()}, or no trades to measure.`);
  else {
    costs.push(
      `On the newest days, entering one bar late, the average trade made ${pct(oos.gross_mean_pct ?? 0, 2)} before the cost and ${pct(oos.mean_pct, 2)} after it (${oos.trades} trades).`,
    );
    costs.push(
      `${oos.exits.take_profit} hit the take profit, ${oos.exits.stop_loss} hit the stop, and ${oos.exits.time} ran to the time exit.`,
    );
    if (oos.mean_pct <= 0) costs.push("The cost is larger than the follow-through, so don't trade this.");
  }

  return [
    {
      title: 'When you may enter',
      lines: [
        `${leader} moves ${s.threshold_pct}% or more within ${lagText(s.lookback_seconds)}.`,
        `${follower} has moved less than ${s.follower_max_move_pct}% over the same ${lagText(s.lookback_seconds)}. If it already moved, the lag is gone, so skip.`,
        'The market is open.',
        'This guide says Paper test only.',
      ],
    },
    {
      title: 'What you trade, and which way',
      lines: [
        `Don't trade ${leader}. It's only the signal.`,
        `When ${leader} moves up, paper-buy ${follower}.`,
        s.allow_short ? `When ${leader} moves down, paper-short ${follower}.` : `When ${leader} moves down, stay out. Shorting is off.`,
      ],
    },
    {
      title: 'Entry timing',
      lines: [
        `Enter at the next bar, ${lagText(delay)} after the signal. You can't trade on the bar the research saw.`,
        "That's slower than the direction hit rate assumes. The net numbers below already include the delay.",
      ],
    },
    {
      title: 'Exit, whichever comes first',
      lines: [
        `Take profit at +${s.take_profit_pct}% from your fill.`,
        `Stop loss at ${pct(-s.stop_loss_pct, 1)} from your fill.`,
        `Time exit ${lagText(s.max_wait_seconds)} after your fill.`,
        `After a signal, wait ${lagText(s.cooldown_seconds)} before the next trade on ${follower}.`,
      ],
    },
    {
      title: 'Position size',
      lines: [`Whole shares only, under your max per position. The bot's default max is ${money(RISK_DEFAULTS.max_position_dollars)}.`],
    },
    {
      title: 'Risk limits',
      lines: [
        `Loss on one trade at the stop: about ${money(lossPerTrade(positionDollars, s.stop_loss_pct, costPct))}.`,
        `Daily worst case: about ${money(dailyWorstCase(positionDollars, s.stop_loss_pct, costPct, s.max_orders_per_day))}, if ${entries} trades all hit the stop.`,
        `With ${s.max_orders_per_day} orders a day, one follower makes at most ${entries} trades, because each trade uses an entry order and an exit order. Exits still go out after the cap, so a position never gets stuck.`,
        'The kill switch on the Bot page is manual. Nothing presses it for you when losses reach this number.',
      ],
    },
    { title: 'Costs and expected move', lines: costs },
    {
      title: 'When not to trade',
      lines: [
        'There are too few events or paper trades to judge.',
        'The direction flipped on the newest days.',
        'The lag is one bar, which stale prices can cause.',
        'The average trade after the delay and the cost is zero or below.',
        'The 95% interval includes zero.',
        "The pair doesn't pass the correction across pairs.",
        'The market is closed.',
        `${leader} moved down and shorting is off.`,
      ],
    },
  ];
}
