/**
 * Pure helpers behind the lead-lag charts: where the cost line sits, whether the average path clears it,
 * and the captions. Kept apart from the SVG so the honest wording is unit-tested.
 */

import { pct } from '@/lib/format';
import { lagText } from '@/lib/lead-lag';

export interface PathPoint {
  offset_seconds: number;
  follower_pct: number;
  follower_low?: number | null;
  follower_high?: number | null;
}

export interface CostCheck {
  /** Where a one-bar-late entry happens, and the average follower level there. */
  entryOffset: number;
  entry: number;
  /** The level the average follower must pass to cover the round-trip cost after that entry. */
  breakEven: number;
  /** Highest average follower level after the entry. */
  peak: number;
  clears: boolean;
  /** True when the band's lower edge at the peak is above break-even. */
  bandClears: boolean | null;
}

/** The break-even line for the average path: entry one bar late, plus the round-trip cost. */
export function costCheck(points: PathPoint[], delaySeconds: number, costPct: number): CostCheck | null {
  const after = points.filter((p) => p.offset_seconds >= delaySeconds);
  if (after.length < 2) return null;
  const [entryPoint, ...rest] = after;
  const breakEven = entryPoint.follower_pct + costPct;
  const best = rest.reduce((a, b) => (b.follower_pct > a.follower_pct ? b : a));
  return {
    entryOffset: entryPoint.offset_seconds,
    entry: entryPoint.follower_pct,
    breakEven,
    peak: best.follower_pct,
    clears: best.follower_pct > breakEven,
    bandClears: best.follower_low == null ? null : best.follower_low > breakEven,
  };
}

export function eventCaption(check: CostCheck | null, costPct: number | null): string {
  if (check === null || costPct === null) return 'The cost line was not computed on this run. Rescan the pair to see it.';
  const gain = pct(check.peak - check.entry, 2);
  if (!check.clears) {
    return `The average follow-through doesn't cover trading costs. After entering one bar late, the average follower path gains at most ${gain}, which never reaches the ${costPct.toFixed(2)}% break-even line.`;
  }
  const band =
    check.bandClears === false
      ? ' The 95% band dips below the line, so the average could still fall short.'
      : check.bandClears
        ? ' The 95% band stays above it too.'
        : '';
  return `After entering one bar late, the average follower path gains up to ${gain}, above the ${costPct.toFixed(2)}% break-even line.${band} Single trades vary around this average.`;
}

/** "Follower lagged by 2 min", with the stale-price warning when the lag is a single bar. */
export function lagLabel(lagSeconds: number | null | undefined, barSeconds: number): string {
  if (lagSeconds === null || lagSeconds === undefined) return 'No clear lag';
  const base = `Follower lagged by ${lagText(lagSeconds)}`;
  return lagSeconds <= barSeconds ? `${base}, one bar. Stale prices look the same.` : base;
}

export function relationshipCaption(lagSeconds: number | null | undefined, noiseBand: number | null | undefined): string {
  const lead =
    'Each bar is how closely the leader lines up with the follower that far later. Bars on the right mean the leader moved first.';
  const noise = noiseBand == null ? ' The noise band was not computed on this run.' : ' Bars inside the shaded band are within noise.';
  const peak =
    lagSeconds == null
      ? ' No bar on the right clears the noise, so there is no clear lag.'
      : ` The tallest bar on the right, at ${lagText(lagSeconds)}, is the measured lag.`;
  return lead + noise + peak;
}
