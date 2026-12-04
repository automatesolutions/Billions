import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { botHref, guideSettings, guideSteps, leadLagGuide, sortResults, VERDICT, verdictOf } from '@/lib/lead-lag';
import { dailyWorstCase, entriesPerDay, HONESTY, lossPerTrade, PAPER_CAVEAT, PAPER_ONLY, sizeOrder } from '@/lib/paper';
import { quantGuide } from '@/lib/quant-guide';
import { LeadLagGuidePanel } from '@/components/lead-lag/guide-panel';
import type { LeadLagGuideSide, LeadLagResult, QuantGate, QuantOk } from '@/types/api';

const root = path.resolve(__dirname, '..', '..');

function side(trades: number, mean: number | null, low: number | null, high: number | null): LeadLagGuideSide {
  const stats = { trades, mean_pct: mean, low_pct: low, high_pct: high, win_rate: 0.6 };
  return { all: stats, out_of_sample: { ...stats, gross_mean_pct: mean === null ? null : mean + 0.1, exits: { take_profit: 20, stop_loss: 10, time: trades - 30 } } };
}

/** A pair that clears every honesty check: second bars, a 5 s lag, a positive interval, passes the correction. */
function passing(overrides: Partial<LeadLagResult> = {}): LeadLagResult {
  return {
    status: 'ok',
    pair_key: 'AMD|NVDA',
    leader: 'NVDA',
    follower: 'AMD',
    source: 'polygon',
    resolution: 'minute',
    bar_seconds: 60,
    days: 60,
    params: { threshold_pct: 0.3, lookback_seconds: 60, max_wait_seconds: 300 },
    lag_seconds: 120,
    lead_strength: 0.05,
    accuracy: 0.61,
    events: 400,
    hits: 244,
    p_value: 0.00001,
    oos_p_value: 0.001,
    in_sample: { accuracy: 0.62, events: 280, days: 42 },
    out_of_sample: { accuracy: 0.6, events: 120, days: 18, direction_held: true },
    avg_follower_move_pct: 0.08,
    avg_lag_seconds: 110,
    windows: { '5': { accuracy: 0.6, events: 30 }, '20': { accuracy: 0.6, events: 90 }, '60': { accuracy: 0.6, events: 400 } },
    confidence: 'moderate',
    run_date: '2026-11-30',
    fdr: { q: 0.1, q_value: 0.02, passes: true, pairs_in_run: 45 },
    guide: {
      rules: {
        threshold_pct: 0.3,
        lookback_seconds: 60,
        max_wait_seconds: 300,
        cooldown_seconds: 300,
        delay_seconds: 60,
        follower_max_move_pct: 0.1,
        take_profit_pct: 0.3,
        stop_loss_pct: 0.2,
      },
      cost: { bps: 10, source: 'default' },
      follower_price: 33,
      price_date: '2026-11-30',
      long_only: side(60, 0.05, 0.01, 0.09),
      both_sides: side(110, -0.01, -0.04, 0.02),
    },
    ...overrides,
  };
}

const withLongOnly = (s: LeadLagGuideSide) => passing({ guide: { ...passing().guide!, long_only: s } });

// ---------------------------------------------------------------- verdict

describe('results table verdict', () => {
  it('replaces the old confidence label and ranks by verdict, then net per trade', () => {
    const best = passing({ leader: 'A', guide: { ...passing().guide!, long_only: side(60, 0.08, 0.02, 0.14) } });
    const pass = passing({ leader: 'B' });
    // A "strong" old label with no edge after costs still ranks below every pair that passes.
    const strongButNoEdge = passing({ leader: 'C', confidence: 'strong', guide: { ...passing().guide!, long_only: side(60, -0.02, -0.05, 0.01) } });
    const early = passing({ leader: 'D', events: 12 });
    expect(verdictOf(strongButNoEdge)).toBe('not_significant');
    expect(VERDICT[verdictOf(early)].label).toBe('Too early to tell');
    expect(sortResults([early, strongButNoEdge, pass, best], 'verdict', true).map((r) => r.leader)).toEqual(['A', 'B', 'C', 'D']);
  });

  it('ignores the market clock, so the table does not change by the minute', () => {
    expect(verdictOf(passing())).toBe('paper_test');
    expect(Object.values(VERDICT).map((v) => v.label)).toEqual(['Paper test only', 'Not significant after costs', 'Too early to tell']);
  });
});

describe('leadLagGuide', () => {
  it('lets a pair that clears every check be paper-tested while the market is open', () => {
    const open = leadLagGuide(passing(), { marketOpen: true });
    expect(open).toMatchObject({ state: 'paper_test', reasons: [], blockers: [], canTrade: true });
    const closed = leadLagGuide(passing(), { marketOpen: false });
    expect(closed.state).toBe('paper_test');
    expect(closed.canTrade).toBe(false);
    expect(closed.blockers[0]).toMatch(/market is closed/);
  });

  it.each([
    ['not enough shared data', passing({ status: 'not_enough_data', message: 'Only 3 trading days.' }), 'Only 3 trading days.'],
    ['too few leader moves', passing({ events: 12 }), 'only 12 qualifying moves'],
    ['an old row without the cost check', passing({ guide: null }), 'Rescan the pair'],
    ['too few out-of-sample trades', withLongOnly(side(12, 0.2, 0.1, 0.3)), 'Only 12 paper trades'],
  ])('is too early to tell with %s', (_, r, reason) => {
    const v = leadLagGuide(r, { marketOpen: true });
    expect(v.state).toBe('too_early');
    expect(v.canTrade).toBe(false);
    expect(v.reasons.join(' ')).toContain(reason);
  });

  it.each([
    ['the direction flipped', passing({ out_of_sample: { ...passing().out_of_sample, direction_held: false } }), 'direction flipped'],
    ['a lag of one bar', passing({ lag_seconds: 60 }), 'Stale prices look the same'],
    ['no clear lag', passing({ lag_seconds: null }), "There's no clear lag"],
    ['a net result at or below zero', withLongOnly(side(60, -0.02, -0.05, 0.01)), 'the average trade on the newest days was'],
    ['an interval that includes zero', withLongOnly(side(60, 0.02, -0.01, 0.05)), 'includes zero'],
    ['a failed correction', passing({ fdr: { q: 0.1, q_value: 0.3, passes: false, pairs_in_run: 45 } }), '45 pairs tested'],
    ['a one-off analysis', passing({ fdr: undefined, run_date: undefined }), 'Add it to your watchlist'],
  ])('is not significant after costs with %s', (_, r, reason) => {
    const v = leadLagGuide(r, { marketOpen: true });
    expect(v.state).toBe('not_significant');
    expect(v.canTrade).toBe(false);
    expect(v.reasons.join(' ')).toContain(reason);
  });

  it('judges the trades that match the shorting choice', () => {
    expect(leadLagGuide(passing(), { allowShort: false }).state).toBe('paper_test');
    const both = leadLagGuide(passing(), { allowShort: true });
    expect(both.state).toBe('not_significant'); // short trades drag the average below zero
    expect(both.stats?.trades).toBe(110);
  });
});

// ---------------------------------------------------------------- settings and the Bot link

describe('guide settings and the Bot link', () => {
  it('uses the tested rules, not the bot defaults', () => {
    expect(guideSettings(passing())).toEqual({
      leader: 'NVDA',
      follower: 'AMD',
      threshold_pct: 0.3,
      lookback_seconds: 60,
      max_wait_seconds: 300,
      follower_max_move_pct: 0.1,
      take_profit_pct: 0.3,
      stop_loss_pct: 0.2,
      cooldown_seconds: 300,
      allow_short: false,
      source: 'alpaca',
      max_position_dollars: 1000,
      max_orders_per_day: 20,
    });
  });

  it('carries every setting in the Bot link', () => {
    const href = botHref(guideSettings(passing(), { allowShort: true, maxDollars: 2500, maxOrders: 10 }));
    expect(href).toBe(
      '/bot?strategy=lead_lag&from=lead-lag&leader=NVDA&followers=AMD&threshold=0.3&lookback=60&max_wait=300&follower_max=0.1' +
        '&take_profit=0.3&stop_loss=0.2&cooldown=300&allow_short=true&source=alpaca&max_dollars=2500&max_orders=10',
    );
  });

  it('only sends settings the Bot page reads', () => {
    const botView = readFileSync(path.resolve(__dirname, '../app/bot/bot-view.tsx'), 'utf8');
    const read = new Set([...botView.matchAll(/(?:from|params\.get)\('([a-z_]+)'/g)].map((m) => m[1]));
    const sent = [...new URL(botHref(guideSettings(passing())), 'http://x').searchParams.keys()];
    expect(sent.filter((k) => !read.has(k))).toEqual([]);
  });
});

// ---------------------------------------------------------------- steps and sizing

describe('guide steps and sizing', () => {
  it('sizes whole shares under the max, as the bot does', () => {
    expect(sizeOrder(1000, 33)).toEqual({ shares: 30, dollars: 990 });
    expect(sizeOrder(1000, 33, -0.5)).toEqual({ shares: 15, dollars: 495 });
    expect(sizeOrder(1000, 1500).shares).toBe(0);
    expect(sizeOrder(0, 10).shares).toBe(0);
  });

  it('derives the daily cap from the order limit, counting exits', () => {
    expect(entriesPerDay(20)).toBe(10);
    expect(entriesPerDay(21)).toBe(11);
    expect(entriesPerDay(1)).toBe(1);
    expect(lossPerTrade(1000, 0.2, 0.1)).toBeCloseTo(3);
    expect(dailyWorstCase(1000, 0.2, 0.1, 20)).toBeCloseTo(30);
  });

  it('writes the steps from the same settings the Bot link carries', () => {
    const r = passing();
    const steps = guideSteps(r, guideSettings(r), 990);
    const text = steps.map((s) => s.lines.join(' ')).join(' ');
    expect(steps.map((s) => s.title)).toEqual([
      'When you may enter',
      'What you trade, and which way',
      'Entry timing',
      'Exit, whichever comes first',
      'Position size',
      'Risk limits',
      'Costs and expected move',
      'When not to trade',
    ]);
    expect(text).toContain('NVDA moves 0.3% or more within 1 min.');
    expect(text).toContain("Don't trade NVDA.");
    expect(text).toContain('When NVDA moves down, stay out. Shorting is off.');
    expect(text).toContain('Enter at the next bar, 1 min after the signal.');
    expect(text).toContain('Take profit at +0.3% from your fill.');
    expect(text).toContain('Time exit 5 min after your fill.');
    expect(text).toContain('about $2.97'); // 990 × (0.2% + 0.1%)
    expect(text).toContain('about $29.70, if 10 trades all hit the stop');
    expect(text).toContain('kill switch on the Bot page is manual');
    expect(text).not.toContain("so don't trade this");
  });

  it('says not to trade when the cost is larger than the follow-through', () => {
    const r = withLongOnly(side(60, -0.03, -0.06, 0.0));
    const text = guideSteps(r, guideSettings(r), 1000).flatMap((s) => s.lines).join(' ');
    expect(text).toContain("The cost is larger than the follow-through, so don't trade this.");
  });

  it('keeps the paper caveat word for word with the bot runner', () => {
    const runner = readFileSync(path.join(root, 'api/services/bot/runner.py'), 'utf8');
    const block = runner.match(/CAVEAT_PAPER = \(([\s\S]*?)\n\)/)![1];
    const text = [...block.matchAll(/"([^"]*)"/g)].map((m) => m[1]).join('');
    expect(PAPER_CAVEAT).toBe(text);
  });
});

// ---------------------------------------------------------------- the panel

describe('LeadLagGuidePanel', () => {
  const market = (is_open: boolean) => ({ is_open, state: is_open ? 'open' : 'after_hours', next_open: null, next_close: null, last_close: '' }) as const;

  it('links a passing pair to the Bot page with the guide settings', () => {
    render(<LeadLagGuidePanel result={passing()} market={market(true)} />);
    expect(screen.getByText('Paper test only')).toBeInTheDocument();
    const link = screen.getByRole('link', { name: /Open the Bot page with these settings/ });
    expect(link.getAttribute('href')).toContain('take_profit=0.3&stop_loss=0.2&cooldown=300');
    expect(screen.getByText(/Paper trades only/)).toBeInTheDocument();
    expect(screen.getByText(/Long 30 shares, about \$990\.00/)).toBeInTheDocument();
  });

  it('turns the Bot link off for a failing pair and says why', () => {
    render(<LeadLagGuidePanel result={passing({ lag_seconds: 60 })} market={market(true)} />);
    expect(screen.getByText('Not significant after costs')).toBeInTheDocument();
    expect(screen.getByText("Don't paper-trade this now.")).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Open the Bot page/ })).toBeNull();
    expect(screen.getByRole('button', { name: /Bot link off: Not significant after costs/ })).toBeDisabled();
  });

  it('turns the Bot link off while the market is closed', () => {
    render(<LeadLagGuidePanel result={passing()} market={market(false)} />);
    expect(screen.getByRole('button', { name: /Bot link off: The market is closed/ })).toBeDisabled();
  });
});

// ---------------------------------------------------------------- Quant

function quant(verdict: QuantOk['live']['verdict'], failing: QuantGate['id'][] = []): Parameters<typeof quantGuide>[0] {
  const ids: QuantGate['id'][] = ['beats_random', 'walk_forward', 'after_costs', 'after_costs_late', 'live_record', 'strength'];
  const gates = ids.map((id) => ({ id, label: id, passed: !failing.includes(id), detail: `${id} detail` }));
  return {
    action: { gates } as unknown as QuantOk['action'],
    live: { verdict, scored: verdict === 'too_early' ? 37 : 140, min_signals: 100 } as QuantOk['live'],
    market: { is_open: true, state: 'open', next_open: null, next_close: null, last_close: '' },
    explain: { flat_overnight: false } as QuantOk['explain'],
  };
}

describe('quantGuide', () => {
  it('is too early until 100 live signals are scored', () => {
    const v = quantGuide(quant('too_early', ['live_record']));
    expect(v.state).toBe('too_early');
    expect(v.reasons[0]).toContain('37 of 100 live signals scored');
  });

  it('is not significant when an edge check fails, including one bar late', () => {
    const v = quantGuide(quant('in_line', ['after_costs_late']));
    expect(v.state).toBe('not_significant');
    expect(v.reasons[0]).toContain('after_costs_late detail');
    expect(quantGuide(quant('underperforming', ['live_record'])).state).toBe('not_significant');
  });

  it('is a paper test when every edge check passes, and says when there is no lean', () => {
    expect(quantGuide(quant('in_line'))).toMatchObject({ state: 'paper_test', blockers: [] });
    expect(quantGuide(quant('outperforming', ['strength'])).blockers[0]).toContain('no clear lean');
  });
});

describe('guide copy', () => {
  it('follows the house style', () => {
    const r = passing();
    const copy = [
      ...Object.values(HONESTY).flatMap((h) => [h.label, h.summary]),
      ...guideSteps(r, guideSettings(r, { allowShort: true }), 990).flatMap((s) => [s.title, ...s.lines]),
      ...leadLagGuide(passing({ lag_seconds: null, fdr: undefined, run_date: undefined }), { marketOpen: false }).reasons,
      PAPER_ONLY,
    ];
    for (const text of copy) {
      expect(text).not.toMatch(/\b(simply|just|easy|seamless(ly)?|delve|please)\b/i);
      expect(text).not.toMatch(/[—–]|\.\.\.|…/);
    }
  });
});
