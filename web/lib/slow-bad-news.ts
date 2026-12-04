/**
 * Pure helpers behind the Slow bad news page: names, number text, the cost line on the path chart,
 * the paper guide's steps, and the line on a stock's Quant page. Kept apart from the UI so the honest
 * wording is unit-tested. The math lives in api/services/slow_bad_news.py.
 */

import { compactDollars, money, pct, signed } from '@/lib/format';
import { NOT_COMPUTED, VERDICT } from '@/lib/lead-lag';
import { HONESTY, type HonestyState } from '@/lib/paper';
import type { SlowBadNewsGroup, SlowBadNewsOk, SlowBadNewsStock, SlowBadNewsSummary, SlowBadNewsVariant } from '@/types/api';

export { VERDICT };

export const GROUP_NAME: Record<SlowBadNewsGroup, string> = {
  slow: 'Slow slide',
  sudden: 'Sudden drop',
  all: 'All losers',
};

export const GROUP_MEANS: Record<SlowBadNewsGroup, string> = {
  slow: 'Big losers that fell on many small down days.',
  sudden: 'Big losers that fell on a few large days.',
  all: 'Every big loser, slow or sudden.',
};

/** 63 trading days as "3 months", 126 as "6 months". */
export function lookbackText(days: number): string {
  const months = Math.round(days / 21);
  return months === 1 ? '1 month' : `${months} months`;
}

export function variantName(v: Pick<SlowBadNewsVariant, 'group' | 'lookback_days'>): string {
  return `${GROUP_NAME[v.group]}, ${lookbackText(v.lookback_days)}`;
}

/** The banner's summary for this strategy. The shared one talks about hit rates and pairs, which don't apply here. */
export const SUMMARY: Record<HonestyState, string> = {
  too_early: "There aren't enough independent months on the newest data to trust the number yet.",
  not_significant: "The slide may show up in the data, but after costs and the correction across versions, there's no proven edge.",
  paper_test: HONESTY.paper_test.summary,
};

export function stateOf(v: SlowBadNewsVariant): HonestyState {
  return v.verdict.state;
}

export function primaryOf(data: SlowBadNewsOk): SlowBadNewsVariant {
  return data.variants.find((v) => v.key === data.primary) ?? data.variants[0];
}

const count = (n: number, word: string) => `${n.toLocaleString('en-US')} ${n === 1 ? word : `${word}s`}`;

/** "+1.19% (35 months)". The count always travels with the average. */
export function monthText(s: SlowBadNewsSummary | null | undefined): string {
  if (!s) return NOT_COMPUTED;
  if (s.periods === 0 || s.mean_pct === null) return 'No months (0)';
  return `${pct(s.mean_pct, 2)} (${count(s.periods, 'month')})`;
}

export function intervalText(s: SlowBadNewsSummary | null | undefined): string {
  if (!s) return NOT_COMPUTED;
  if (s.low_pct === null || s.high_pct === null) return 'Too few months';
  return `${pct(s.low_pct, 2)} to ${pct(s.high_pct, 2)}`;
}

/** "Saved 1.35% a month" or "Cost 0.20% a month" against the benchmark, before any cost. */
export function avoidedText(s: SlowBadNewsSummary | null | undefined): string {
  if (!s || s.avoided_pct === null) return NOT_COMPUTED;
  const size = Math.abs(s.avoided_pct).toFixed(2);
  return s.avoided_pct >= 0 ? `Saved ${size}% a month` : `Cost ${size}% a month`;
}

export function beatsRandomText(share: number | null | undefined): string {
  if (share === null || share === undefined || !Number.isFinite(share)) return NOT_COMPUTED;
  return `${Math.round(share * 100)}% of random groups`;
}

export function fdrText(v: Pick<SlowBadNewsVariant, 'fdr'>): string {
  if (!v.fdr) return 'Not tested';
  const q = v.fdr.q_value < 0.001 ? 'under 0.001' : v.fdr.q_value.toFixed(3);
  return `${v.fdr.passes ? 'Passes' : "Doesn't pass"} (q = ${q}, ${v.fdr.versions} versions)`;
}

/** Slide score as "−0.21". Lower means more of the fall came on small down days. */
export function slideText(id: number): string {
  return signed(id, 2);
}

/** Variants in the table's order: the main test first, then by lookback and group. */
export function orderedVariants(variants: SlowBadNewsVariant[]): SlowBadNewsVariant[] {
  const groupRank: Record<SlowBadNewsGroup, number> = { slow: 0, sudden: 1, all: 2 };
  return [...variants].sort(
    (a, b) => Number(b.primary) - Number(a.primary) || a.lookback_days - b.lookback_days || groupRank[a.group] - groupRank[b.group],
  );
}

// ---------------------------------------------------------------- path chart

export interface PathCheck {
  /** Last day of the hold and the average group-minus-benchmark there. */
  exitDay: number;
  exit: number;
  /** The level the group must fall below for the hedged short to cover its cost. */
  breakEven: number;
  clears: boolean;
  /** True when the band's upper edge at the exit is below break-even too. Null when there's no band. */
  bandClears: boolean | null;
}

/** Where the average path ends against the break-even line for a hedged short: minus the cost per month. */
export function pathCheck(path: SlowBadNewsVariant['path'], costPct: number): PathCheck | null {
  const points = path.filter((p) => p.excess_pct !== null);
  if (points.length < 2) return null;
  const last = points[points.length - 1];
  const breakEven = -costPct;
  const exit = last.excess_pct as number;
  return {
    exitDay: last.day,
    exit,
    breakEven,
    clears: exit < breakEven,
    bandClears: last.high_pct == null ? null : last.high_pct < breakEven,
  };
}

export function pathCaption(check: PathCheck | null, costPct: number, benchmark: string): string {
  if (check === null) return 'There are too few months on the newest data to draw an average path.';
  const against = benchmark === 'SPY' ? 'SPY' : 'the average stock';
  if (!check.clears) {
    return `On average the group ended ${pct(check.exit, 2)} against ${against} after ${check.exitDay} trading days. That doesn't reach the ${pct(-costPct, 2)} break-even line, so a hedged paper-short lost money after costs.`;
  }
  const band =
    check.bandClears === false
      ? ' The 95% band crosses back above the line, so the average could still fall short.'
      : check.bandClears
        ? ' The 95% band stays below it too.'
        : '';
  return `On average the group ended ${pct(check.exit, 2)} against ${against} after ${check.exitDay} trading days, past the ${pct(-costPct, 2)} break-even line.${band} Single months vary a lot around this average.`;
}

// ---------------------------------------------------------------- paper guide

export type GuideMode = 'avoid' | 'short';

export interface GuideStep {
  title: string;
  lines: string[];
}

/** Equal dollars per stock on the short side, and the same total in SPY on the long side. */
export function shortPlan(totalDollars: number, stocks: number): { perStock: number; hedge: number } {
  if (!(totalDollars > 0) || stocks <= 0) return { perStock: 0, hedge: 0 };
  return { perStock: totalDollars / stocks, hedge: totalDollars };
}

/** The note under the honesty banner: what this state means for each way of using the list. */
export function guideNote(state: HonestyState, mode: GuideMode): string {
  if (mode === 'avoid') {
    return state === 'paper_test'
      ? 'Skipping these stocks costs nothing. On past data it would have kept you out of stocks that kept falling behind.'
      : "Skipping these stocks costs nothing, but with this verdict it isn't a proven way to improve your results.";
  }
  return state === 'paper_test'
    ? 'Every check passed. You may test the hedged short with paper trades. That still isn\'t proof it works with real money.'
    : "Don't open the hedged paper-short now. The steps below show how it was tested, so you can follow along.";
}

/**
 * The numbered steps for one way of using the list. Every value comes from the run, so the page and the
 * research can't disagree. `totalDollars` is the short side's size from the calculator.
 */
export function guideSteps(data: SlowBadNewsOk, mode: GuideMode, totalDollars: number): GuideStep[] {
  const v = primaryOf(data);
  const months = lookbackText(v.lookback_days);
  const hold = data.rules.hold_days;
  const slow = data.today.filter((r) => r.group === 'slow');
  const oos = v.out_of_sample;
  const ins = v.in_sample;

  if (mode === 'avoid') {
    return [
      {
        title: 'What the list is',
        lines: [
          `Stocks among the biggest ${months} losers that fell on many small down days. Today there are ${slow.length}.`,
          `Each one costs at least $${data.rules.min_price} and trades at least ${compactDollars(data.rules.min_dollar_volume)} a day.`,
        ],
      },
      {
        title: 'How to use it',
        lines: [
          'Before you paper-buy a stock, check whether it is on the list.',
          'If it is, skip it, or wait until it drops off the list.',
          "Don't short a stock because it's on the list. That's a different trade with its own risks.",
        ],
      },
      {
        title: 'How long a flag lasts',
        lines: [
          `The research held each group for ${hold} trading days, about one month, starting the day after the list date.`,
          'The list updates once a week after the close. A stock can stay on it for several weeks.',
        ],
      },
      {
        title: 'What skipping saved on past data',
        lines: [
          `On the newest ${count(oos.periods, 'month')}: ${avoidedText(oos).toLowerCase()} against ${data.benchmark}.`,
          `On the older ${count(ins.periods, 'month')}: ${avoidedText(ins).toLowerCase()}.`,
          'These are averages before any cost. Single months swing much more.',
        ],
      },
    ];
  }

  const plan = shortPlan(totalDollars, slow.length);
  return [
    {
      title: 'When you may enter',
      lines: [
        'This guide says Paper test only.',
        `A new list is out. Enter at the close of the trading day after the list date, as the research did.`,
        "Your paper account lets you short the stock. If it won't, leave that stock out.",
      ],
    },
    {
      title: 'What you trade',
      lines: [
        `Paper-short every stock on the slow-slide list, with equal dollars in each. Today that's ${count(slow.length, 'stock')}.`,
        `Paper-buy ${data.benchmark} for the same total, so a market rally or fall mostly cancels out.`,
        "You're betting the slow sliders keep falling behind the market, not that the market falls.",
      ],
    },
    {
      title: 'Exit',
      lines: [
        `Close every short and the ${data.benchmark} position ${hold} trading days after you enter.`,
        "The research has no stop loss. A short's loss has no cap: one buyout or surprise can double a stock overnight.",
      ],
    },
    {
      title: 'Position size',
      lines: [
        `With ${money(totalDollars)} on the short side, that's about ${money(plan.perStock)} per stock and ${money(plan.hedge)} of ${data.benchmark}.`,
        'Whole shares only. Round each stock down, and skip any stock where one share costs more than its slice.',
      ],
    },
    {
      title: 'Costs and expected result',
      lines: [
        `Assumed cost per month: ${data.costs.per_period_pct.toFixed(2)}%. That's ${data.costs.stock_bps / 100}% for the stock's round trip, ${data.costs.hedge_bps / 100}% for ${data.benchmark}'s, and ${data.costs.borrow_pct_year}% a year to borrow.`,
        `On the newest months, the average net was ${monthText(oos)}, with a 95% interval of ${intervalText(oos)}.`,
        'Hard-to-borrow stocks can cost far more than 0.5% a year, so real costs can be higher.',
      ],
    },
    {
      title: 'When not to trade',
      lines: [
        'There are too few months on the newest data to judge.',
        'The average month after costs is zero or below, or its 95% interval includes zero.',
        'It lost money on the older months.',
        'It beat fewer than 95% of random groups of the same size.',
        `It doesn't pass after the correction for the ${data.variants.length} versions we tested.`,
        "Your paper account can't borrow the stock.",
      ],
    },
  ];
}

// ---------------------------------------------------------------- one stock on the Quant page

export interface StockLine {
  tone: 'down' | 'muted';
  title: string;
  body: string;
}

export function stockLine(s: SlowBadNewsStock): StockLine {
  if (s.status === 'not_run') {
    return { tone: 'muted', title: 'Not checked yet', body: "The weekly slow-bad-news run hasn't happened yet. It runs after the close." };
  }
  if (!s.listed) {
    return {
      tone: 'muted',
      title: 'Not on the list',
      body: `${s.ticker} isn't among the biggest 3-month losers that pass our price and volume screens.`,
    };
  }
  const fall = pct(s.past_return_pct, 1);
  if (s.group === 'slow') {
    return {
      tone: 'down',
      title: 'On the slow-slide list',
      body: `${s.ticker} is ${fall} over 3 months, mostly on small down days (slide score ${slideText(s.id)}). On past data, stocks like this kept falling behind, but the effect isn't proven.`,
    };
  }
  return {
    tone: 'muted',
    title: 'A sudden drop, not a slow slide',
    body: `${s.ticker} is ${fall} over 3 months, mostly on a few big days (slide score ${slideText(s.id)}). Big single drops tend to be priced in faster.`,
  };
}

export function verdictLabel(state: HonestyState): string {
  return HONESTY[state].label;
}
