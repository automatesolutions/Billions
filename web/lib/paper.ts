/**
 * Paper-trading wording and sizing shared by every execution guide. The sizing matches
 * api/services/bot/risk.py: whole shares under the max position, and exits count toward the daily order cap.
 */

export const PAPER_ONLY = 'Paper trades only. This guide never places a real order.';

/** Same text as CAVEAT_PAPER in api/services/bot/runner.py (a test keeps them in step). */
export const PAPER_CAVEAT =
  "Paper fills aren't real fills. Alpaca fills paper orders against the quote with no queue position or market impact, so real slippage would be worse.";

/** The three honesty states every guide uses. Only "Paper test only" lets you start the bot. */
export type HonestyState = 'too_early' | 'not_significant' | 'paper_test';

export const HONESTY: Record<HonestyState, { label: string; summary: string; tone: 'muted' | 'down' | 'up' }> = {
  too_early: {
    label: 'Too early to tell',
    summary: "There isn't enough data to trust the number yet.",
    tone: 'muted',
  },
  not_significant: {
    label: 'Not significant after costs',
    summary: "The hit rate may look fine, but after the entry delay, the cost, and the correction across pairs, there's no proven edge.",
    tone: 'down',
  },
  paper_test: {
    label: 'Paper test only',
    summary: 'Every honesty check passed. You may test it with paper trades. That still isn\'t proof it works with real money.',
    tone: 'up',
  },
};

export const RISK_DEFAULTS ={ max_position_dollars: 1000, max_orders_per_day: 20 } as const;

/** Whole shares under `maxDollars × |fraction|`, as risk.py sizes an entry. Zero when one share doesn't fit. */
export function sizeOrder(maxDollars: number, price: number, fraction = 1): { shares: number; dollars: number } {
  const room = maxDollars * Math.abs(fraction);
  if (!(room > 0) || !(price > 0)) return { shares: 0, dollars: 0 };
  const shares = Math.floor(room / price);
  return { shares, dollars: shares * price };
}

/**
 * Most entries one follower can make in a day. Each round trip uses two orders (entry and exit), and the bot
 * refuses an entry once the count reaches the cap, while exits still go out. One follower holds one trade at a time.
 */
export function entriesPerDay(maxOrders: number): number {
  return Math.max(0, Math.ceil(maxOrders / 2));
}

/** Loss on one trade that hits the stop, plus the round-trip cost. A real stop can fill worse than this. */
export function lossPerTrade(positionDollars: number, stopPct: number, costPct: number): number {
  return positionDollars * ((stopPct + costPct) / 100);
}

export function dailyWorstCase(positionDollars: number, stopPct: number, costPct: number, maxOrders: number): number {
  return entriesPerDay(maxOrders) * lossPerTrade(positionDollars, stopPct, costPct);
}
