import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { coveringTicks, niceTicks } from '@/lib/chart';
import { costCheck, eventCaption, lagLabel, relationshipCaption } from '@/lib/lead-lag-chart';
import { EventPathChart } from '@/components/charts/lead-lag-charts';

// jsdom has no ResizeObserver; the chart only needs it to measure its width.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

/** Average follower path at -1, 0, +1, ... +4 minutes, with an optional band of ± `half`. */
function path(follower: number[], half?: number) {
  return follower.map((f, i) => ({
    offset_seconds: (i - 1) * 60,
    leader_pct: i === 0 ? -0.35 : 0,
    follower_pct: f,
    follower_low: half === undefined ? null : f - half,
    follower_high: half === undefined ? null : f + half,
  }));
}

describe('coveringTicks', () => {
  it('reaches past the data so lines stay on the chart', () => {
    expect(niceTicks(-0.37, 0.29, 4).at(-1)).toBeLessThan(0.29); // the old bug: the top tick sat below the data
    const t = coveringTicks(-0.37, 0.29, 4);
    expect(t[0]).toBeLessThanOrEqual(-0.37);
    expect(t.at(-1)).toBeGreaterThanOrEqual(0.29);
    expect(coveringTicks(0, 0.2, 4)).toEqual(niceTicks(0, 0.2, 4)); // already covered: unchanged
    expect(coveringTicks(1, 1)).toEqual([0, 1, 2]);
  });
});

describe('cost line and caption', () => {
  it('a planted lead clears the break-even line', () => {
    const check = costCheck(path([0, 0, 0.05, 0.4, 0.4, 0.4], 0.02), 60, 0.1)!;
    expect(check).toMatchObject({ entryOffset: 60, entry: 0.05, peak: 0.4, clears: true, bandClears: true });
    expect(check.breakEven).toBeCloseTo(0.15);
    expect(eventCaption(check, 0.1)).toContain('above the 0.10% break-even line. The 95% band stays above it too.');
  });

  it('noise does not cover costs', () => {
    const check = costCheck(path([0, 0, 0.01, -0.01, 0.02, 0.0], 0.05), 60, 0.1)!;
    expect(check.clears).toBe(false);
    expect(eventCaption(check, 0.1)).toMatch(/^The average follow-through doesn't cover trading costs\./);
  });

  it('a lead smaller than the cost is not an edge', () => {
    const check = costCheck(path([0, 0, 0, 0.05, 0.08, 0.08]), 60, 0.1)!;
    expect(check.peak).toBeGreaterThan(check.entry); // the follower does follow
    expect(check.clears).toBe(false); // by less than the cost
  });

  it('a lead that happens inside the bar you cannot trade is missed', () => {
    const check = costCheck(path([0, 0, 0.4, 0.4, 0.4, 0.4]), 60, 0.1)!;
    expect(check.entry).toBe(0.4);
    expect(check.clears).toBe(false);
  });

  it('says when the band dips below the line, and when nothing was computed', () => {
    const check = costCheck(path([0, 0, 0.05, 0.2, 0.2, 0.2], 0.1), 60, 0.1)!;
    expect(check.clears).toBe(true);
    expect(eventCaption(check, 0.1)).toContain('could still fall short');
    expect(costCheck(path([0, 0]), 60, 0.1)).toBeNull();
    expect(eventCaption(null, null)).toContain('not computed on this run');
  });
});

describe('lag labels', () => {
  it('marks a one-bar lag as possibly stale prices', () => {
    expect(lagLabel(120, 60)).toBe('Follower lagged by 2 min');
    expect(lagLabel(60, 60)).toBe('Follower lagged by 1 min, one bar. Stale prices look the same.');
    expect(lagLabel(5, 1)).toBe('Follower lagged by 5 s');
    expect(lagLabel(null, 60)).toBe('No clear lag');
    expect(relationshipCaption(null, null)).toContain('noise band was not computed');
    expect(relationshipCaption(120, 0.01)).toContain('at 2 min, is the measured lag');
  });
});

describe('EventPathChart', () => {
  it('captions an old row honestly and a new row with the cost check', () => {
    const { rerender } = render(<EventPathChart points={path([0, 0, 0.05, 0.4, 0.4, 0.4])} />);
    expect(screen.getByText(/cost line was not computed on this run/)).toBeInTheDocument();
    rerender(<EventPathChart points={path([0, 0, 0.01, 0.0, 0.02, 0.0], 0.05)} costPct={0.1} delaySeconds={60} />);
    expect(screen.getByText(/doesn't cover trading costs/)).toBeInTheDocument();
    expect(screen.getByText('95% band for the average')).toBeInTheDocument();
  });
});
