import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {
  avoidedText,
  beatsRandomText,
  fdrText,
  guideNote,
  guideSteps,
  intervalText,
  lookbackText,
  monthText,
  orderedVariants,
  pathCaption,
  pathCheck,
  shortPlan,
  slideText,
  stockLine,
  variantName,
} from '@/lib/slow-bad-news';
import { PAPER_ONLY } from '@/lib/paper';
import type { SlowBadNewsOk, SlowBadNewsVariant } from '@/types/api';
import { SlowBadNewsGuide } from '@/components/slow-bad-news/guide-panel';
import { SlowBadNewsView } from '@/app/quant/slow-bad-news/slow-bad-news-view';

// jsdom has no ResizeObserver; the charts only need it to measure their width.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

const BANNED = /\b(simply|just|easy|easily|seamless(ly)?|delve|please|leverage|unlock|robust|empower|harness|game-changer|cutting-edge)\b/i;

function summary(mean: number | null, low: number | null, high: number | null, periods = 35, avoided: number | null = 1.35) {
  return { periods, mean_pct: mean, low_pct: low, high_pct: high, win_rate: 0.55, avoided_pct: avoided, avg_size: 77, start: '2023-12-08', end: '2026-11-30' };
}

function variant(over: Partial<SlowBadNewsVariant> = {}): SlowBadNewsVariant {
  return {
    key: 'slow_63',
    lookback_days: 63,
    group: 'slow',
    primary: true,
    in_sample: summary(-0.04, -0.9, 0.8, 82, 0.12),
    out_of_sample: { ...summary(1.19, -0.86, 3.24), p_value: 0.131, beats_random: 1 },
    path: Array.from({ length: 22 }, (_, day) => ({ day, excess_pct: -0.06 * day, low_pct: -0.06 * day - 1, high_pct: -0.06 * day + 1 })),
    series: [
      { date: '2017-03-06', net_pct: -2.1, size: 70, out_of_sample: false },
      { date: '2024-01-08', net_pct: 3.4, size: 80, out_of_sample: true },
    ],
    fdr: { q_value: 0.307, passes: false, q: 0.1, versions: 6 },
    verdict: {
      state: 'not_significant',
      reasons: [
        'The 95% interval (-0.86% to +3.24%) includes zero, so the average could be luck.',
        "It lost money on the older months, so the newest result isn't steady.",
        "It doesn't pass after we correct for the 6 versions we tested.",
      ],
    },
    ...over,
  };
}

function payload(primary = variant()): SlowBadNewsOk {
  const others = (['sudden', 'all'] as const).map((group) => variant({ key: `${group}_63`, group, primary: false }));
  const longer = (['slow', 'sudden', 'all'] as const).map((group) => variant({ key: `${group}_126`, group, lookback_days: 126, primary: false }));
  return {
    status: 'ok',
    price_date: '2026-12-02',
    history_start: '2016-12-05',
    symbols: 3912,
    benchmark: 'SPY',
    rules: {
      lookbacks: [63, 126],
      hold_days: 21,
      delay_days: 1,
      loser_share: 0.2,
      min_price: 3,
      min_dollar_volume: 15e6,
      in_sample_share: 0.7,
      min_oos_periods: 20,
      random_draws: 1000,
    },
    costs: { stock_bps: 10, hedge_bps: 2, borrow_pct_year: 0.5, per_period_pct: 0.1617 },
    primary: 'slow_63',
    variants: [...longer, ...others, primary],
    today: [
      { ticker: 'WAFD', group: 'slow', past_return_pct: -18.2, id: -0.21, price: 28.4, dollar_volume: 42e6 },
      { ticker: 'GGAL', group: 'slow', past_return_pct: -24.5, id: -0.17, price: 41.2, dollar_volume: 90e6 },
      { ticker: 'SOUN', group: 'sudden', past_return_pct: -35.1, id: 0.05, price: 9.8, dollar_volume: 300e6 },
    ],
    computed_at: '2026-12-03T10:00:00',
  };
}

const passing = variant({
  in_sample: summary(0.4, 0.1, 0.7, 82, 0.6),
  out_of_sample: { ...summary(1.2, 0.3, 2.1), p_value: 0.004, beats_random: 0.99 },
  fdr: { q_value: 0.02, passes: true, q: 0.1, versions: 6 },
  verdict: { state: 'paper_test', reasons: [] },
});

describe('number text', () => {
  it('keeps the count with every average', () => {
    expect(monthText(summary(1.19, -0.86, 3.24))).toBe('+1.19% (35 months)');
    expect(monthText(summary(-0.04, null, null, 1))).toBe('−0.04% (1 month)');
    expect(monthText(summary(null, null, null, 0))).toBe('No months (0)');
    expect(intervalText(summary(1, -0.86, 3.24))).toBe('−0.86% to +3.24%');
    expect(intervalText(summary(1, null, null, 1))).toBe('Too few months');
  });

  it('says what skipping saved or cost', () => {
    expect(avoidedText(summary(0, 0, 0, 35, 1.35))).toBe('Saved 1.35% a month');
    expect(avoidedText(summary(0, 0, 0, 35, -0.2))).toBe('Cost 0.20% a month');
  });

  it('names versions and checks plainly', () => {
    expect(lookbackText(63)).toBe('3 months');
    expect(lookbackText(126)).toBe('6 months');
    expect(variantName({ group: 'sudden', lookback_days: 126 })).toBe('Sudden drop, 6 months');
    expect(beatsRandomText(0.78)).toBe('78% of random groups');
    expect(fdrText(variant())).toBe("Doesn't pass (q = 0.307, 6 versions)");
    expect(fdrText({ fdr: null })).toBe('Not tested');
    expect(slideText(-0.2134)).toBe('−0.21');
    expect(slideText(0)).toBe('0.00');
  });

  it('puts the main test first, whatever the order from the API', () => {
    const keys = orderedVariants(payload().variants).map((v) => v.key);
    expect(keys).toEqual(['slow_63', 'sudden_63', 'all_63', 'slow_126', 'sudden_126', 'all_126']);
  });
});

describe('path chart cost line', () => {
  const path = (end: number, half: number | null) =>
    [0, 10, 21].map((day) => ({ day, excess_pct: (end * day) / 21, low_pct: half === null ? null : (end * day) / 21 - half, high_pct: half === null ? null : (end * day) / 21 + half }));

  it('a planted slide clears the break-even line', () => {
    const check = pathCheck(path(-2, 0.5), 0.16)!;
    expect(check).toMatchObject({ exitDay: 21, exit: -2, breakEven: -0.16, clears: true, bandClears: true });
    expect(pathCaption(check, 0.16, 'SPY')).toContain('past the −0.16% break-even line. The 95% band stays below it too.');
  });

  it('a slide smaller than the cost does not clear it', () => {
    const check = pathCheck(path(-0.1, 0.5), 0.16)!;
    expect(check.clears).toBe(false);
    expect(pathCaption(check, 0.16, 'SPY')).toContain("doesn't reach the −0.16% break-even line, so a hedged paper-short lost money after costs");
  });

  it('warns when the band crosses back above the line', () => {
    const check = pathCheck(path(-1, 2), 0.16)!;
    expect(check).toMatchObject({ clears: true, bandClears: false });
    expect(pathCaption(check, 0.16, 'SPY')).toContain('the average could still fall short');
  });

  it('says so when there is no path yet', () => {
    expect(pathCheck([], 0.16)).toBeNull();
    expect(pathCaption(null, 0.16, 'SPY')).toBe('There are too few months on the newest data to draw an average path.');
  });
});

describe('paper guide', () => {
  it('sizes equal dollars per stock and the same total in SPY', () => {
    expect(shortPlan(1000, 4)).toEqual({ perStock: 250, hedge: 1000 });
    expect(shortPlan(1000, 0)).toEqual({ perStock: 0, hedge: 0 });
  });

  it('the avoid list never tells you to short', () => {
    const lines = guideSteps(payload(), 'avoid', 1000).flatMap((s) => s.lines);
    expect(lines).toContain("Don't short a stock because it's on the list. That's a different trade with its own risks.");
    expect(lines.join(' ')).toContain('Today there are 2.');
    expect(lines.join(' ')).toContain('saved 1.35% a month against SPY');
  });

  it('the hedged short says the loss has no cap and shows the size', () => {
    const steps = guideSteps(payload(), 'short', 1000);
    const lines = steps.flatMap((s) => s.lines).join(' ');
    expect(steps.map((s) => s.title)).toEqual(['When you may enter', 'What you trade', 'Exit', 'Position size', 'Costs and expected result', 'When not to trade']);
    expect(lines).toContain("A short's loss has no cap");
    expect(lines).toContain('about $500.00 per stock and $1,000.00 of SPY');
    expect(lines).toContain('Assumed cost per month: 0.16%');
  });

  it('the note follows the verdict', () => {
    expect(guideNote('not_significant', 'short')).toContain("Don't open the hedged paper-short now.");
    expect(guideNote('too_early', 'avoid')).toContain("isn't a proven way");
    expect(guideNote('paper_test', 'short')).toContain("still isn't proof");
  });

  it('every string follows the house style', () => {
    const text = [
      ...guideSteps(payload(), 'avoid', 1000),
      ...guideSteps(payload(), 'short', 1000),
    ].flatMap((s) => [s.title, ...s.lines]);
    text.push(...(['avoid', 'short'] as const).flatMap((m) => [guideNote('paper_test', m), guideNote('not_significant', m)]));
    for (const t of text) {
      expect(t).not.toMatch(BANNED);
      expect(t).not.toMatch(/[—–]|\.\.\.|…/);
    }
  });

  it('says Paper trades only, has no Bot link, and starts on the avoid list', async () => {
    render(<SlowBadNewsGuide data={payload()} />);
    expect(screen.getByText(PAPER_ONLY)).toBeInTheDocument();
    expect(screen.queryByRole('link')).toBeNull();
    expect(screen.getByRole('radio', { name: /Avoid list/ })).toBeChecked();
    expect(screen.getByText("Don't paper-trade this now.")).toBeInTheDocument();
    expect(screen.queryByText(/hit rate|pairs/)).toBeNull(); // the lead-lag summary doesn't fit this strategy
    await userEvent.click(screen.getByRole('radio', { name: /Hedged paper-short/ }));
    expect(screen.getByText("A new list is out. Enter at the close of the trading day after the list date, as the research did.")).toBeInTheDocument();
    expect(screen.queryByRole('link')).toBeNull();
  });

  it('a passing run drops the stay-out line', () => {
    render(<SlowBadNewsGuide data={payload(passing)} />);
    expect(screen.getByText('Paper test only')).toBeInTheDocument();
    expect(screen.queryByText("Don't paper-trade this now.")).toBeNull();
  });
});

describe('one stock on the Quant page', () => {
  it('covers every case in plain words', () => {
    expect(stockLine({ status: 'not_run', ticker: 'AAPL' }).title).toBe('Not checked yet');
    expect(stockLine({ status: 'ok', ticker: 'AAPL', listed: false, price_date: '2026-12-02' }).body).toContain("AAPL isn't among the biggest 3-month losers");
    const slow = stockLine({ status: 'ok', listed: true, price_date: '2026-12-02', ...payload().today[0] });
    expect(slow).toMatchObject({ tone: 'down', title: 'On the slow-slide list' });
    expect(slow.body).toContain("the effect isn't proven");
    expect(stockLine({ status: 'ok', listed: true, price_date: '2026-12-02', ...payload().today[2] }).title).toBe('A sudden drop, not a slow slide');
  });
});

describe('Slow bad news page', () => {
  it('leads with the main test and its honest verdict', () => {
    render(<SlowBadNewsView data={payload()} />);
    const verdict = screen.getByRole('heading', { name: 'Slow slide, 3 months' });
    const panel = verdict.closest('section')!;
    expect(within(panel).getByText('Main test, set before we looked at the data')).toBeInTheDocument();
    expect(within(panel).getAllByText('Not significant after costs').length).toBeGreaterThan(0);
    expect(within(panel).getByText("It lost money on the older months, so the newest result isn't steady.")).toBeInTheDocument();
    expect(screen.getAllByText(/delisted/).length).toBeGreaterThan(0);
  });

  it('shows the slow-slide list by default and links each ticker to its Quant page', async () => {
    render(<SlowBadNewsView data={payload()} />);
    expect(screen.getByRole('heading', { name: "Today's slow-slide list: 2 stocks" })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'WAFD' })).toHaveAttribute('href', '/quant/WAFD?interval=1d');
    expect(screen.queryByRole('link', { name: 'SOUN' })).toBeNull();
    await userEvent.click(screen.getByRole('checkbox', { name: 'Show sudden drops too' }));
    expect(screen.getByRole('link', { name: 'SOUN' })).toBeInTheDocument();
    expect(screen.queryAllByRole('link').some((a) => a.getAttribute('href')?.startsWith('/bot'))).toBe(false);
  });

  it('shows the first 25 stocks, then the rest on request', async () => {
    const data = payload();
    data.today = Array.from({ length: 30 }, (_, i) => ({ ...data.today[0], ticker: `T${i}` }));
    render(<SlowBadNewsView data={data} />);
    expect(screen.getByRole('link', { name: 'T24' })).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'T25' })).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: 'Show all 30 stocks' }));
    expect(screen.getByRole('link', { name: 'T29' })).toBeInTheDocument();
  });
});
