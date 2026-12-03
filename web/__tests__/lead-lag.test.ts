import { describe, expect, it } from 'vitest';
import { accuracyText, chanceText, costText, fdrText, intervalText, lagText, netText, sortResults } from '@/lib/lead-lag';
import type { LeadLagResult } from '@/types/api';

const row = (leader: string, accuracy: number | null, oos: number | null) =>
  ({ leader, follower: 'X', accuracy, out_of_sample: { accuracy: oos }, lag_seconds: 60 }) as unknown as LeadLagResult;

describe('lead-lag helpers', () => {
  it('always shows the sample count next to accuracy', () => {
    expect(accuracyText(0.6789, 412)).toBe('68% (412 events)');
    expect(accuracyText(1, 1)).toBe('100% (1 event)');
    expect(accuracyText(null, 0)).toBe('No events (0)');
    expect(accuracyText(0.5, 1250)).toBe('50% (1,250 events)');
  });

  it('formats lags', () => {
    expect(lagText(5)).toBe('5 s');
    expect(lagText(120)).toBe('2 min');
    expect(lagText(90)).toBe('1.5 min');
    expect(lagText(null)).toBe('No clear lag');
  });

  it('sorts by hit rate and out-of-sample hit rate', () => {
    const rows = [row('A', 0.7, 0.6), row('B', 0.8, 0.75), row('C', 0.9, 0.5), row('D', 0.72, 0.7)];
    expect(sortResults(rows, 'accuracy', false).map((r) => r.leader)).toEqual(['A', 'D', 'B', 'C']);
    expect(sortResults(rows, 'oos', true).map((r) => r.leader)).toEqual(['B', 'D', 'A', 'C']);
  });

  it('words the p-value as a chance', () => {
    expect(chanceText(0.00823)).toBe('0.82%');
    expect(chanceText(0.00001)).toBe('Under 0.01%');
    expect(chanceText(0.00001, true)).toBe('under 0.01%');
    expect(chanceText(undefined)).toBe('Not computed on this run');
  });

  it('says when the correction is missing instead of guessing', () => {
    const fdr = { q: 0.1, q_value: 0.0123, passes: true, pairs_in_run: 45 };
    expect(fdrText({ status: 'ok', fdr, run_date: '2026-06-01' })).toBe('Passes (q = 0.012, 45 pairs tested)');
    expect(fdrText({ status: 'ok', fdr: { ...fdr, q_value: 0.4, passes: false }, run_date: '2026-06-01' })).toBe(
      "Doesn't pass (q = 0.400, 45 pairs tested)",
    );
    expect(fdrText({ status: 'ok', fdr: { ...fdr, q_value: 0.0001, pairs_in_run: 1 }, run_date: 'x' })).toBe(
      'Passes (q = under 0.001, 1 pair tested)',
    );
    expect(fdrText({ status: 'ok', fdr: null, run_date: '2026-06-01' })).toBe('Not computed on this run');
    expect(fdrText({ status: 'ok', fdr: undefined, run_date: undefined })).toBe('Not part of a scan run');
    expect(fdrText({ status: 'not_enough_data', fdr: null, run_date: 'x' })).toBe('Not tested');
  });

  it('shows net per trade, its interval, and the cost honestly', () => {
    const s = { trades: 139, mean_pct: 0.1914, low_pct: 0.1814, high_pct: 0.2014, win_rate: 0.97 };
    expect(netText(s)).toBe('+0.19% (139 trades)');
    expect(intervalText(s)).toBe('+0.18% to +0.20%');
    expect(intervalText({ ...s, low_pct: -0.05 })).toBe('−0.05% to +0.20%');
    expect(netText({ ...s, trades: 0, mean_pct: null })).toBe('No trades (0)');
    expect(intervalText({ ...s, trades: 1, low_pct: null, high_pct: null })).toBe('Too few trades');
    expect(netText(undefined)).toBe('Not computed on this run');
    expect(costText({ bps: 10, source: 'default' })).toBe('0.10% (default)');
    expect(costText({ bps: 3.4, source: 'live_spread' })).toBe('0.03% (live IEX spread)');
    expect(costText(null)).toBe('Not computed on this run');
  });
});
