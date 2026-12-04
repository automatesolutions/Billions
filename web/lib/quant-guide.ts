import type { HonestyState } from '@/lib/paper';
import type { QuantGate, QuantOk } from '@/types/api';

/** Gates that test the edge itself. A failure here means "Not significant after costs". */
const EDGE_GATES: QuantGate['id'][] = ['beats_random', 'walk_forward', 'after_costs', 'after_costs_late'];

export interface QuantGuideVerdict {
  state: HonestyState;
  reasons: string[];
  /** Conditions that keep the guide flat right now even when the edge checks pass. */
  blockers: string[];
}

/**
 * The Quant page's honesty state. "Too early to tell" until the live record has enough scored signals,
 * then "Not significant after costs" if any edge check fails or the live record is clearly worse than the backtest.
 */
export function quantGuide(data: Pick<QuantOk, 'action' | 'live' | 'market' | 'explain'>): QuantGuideVerdict {
  const { live, action } = data;
  const failed = (id: QuantGate['id']) => action.gates.find((g) => g.id === id && !g.passed);
  const blockers: string[] = [];
  const session = failed('same_session');
  if (session) blockers.push(session.detail);
  else if (data.explain.flat_overnight && !data.market.is_open) blockers.push('The market is closed. Wait for the next session.');
  const lean = failed('strength');
  if (lean) blockers.push(`The model has no clear lean for the next bar. ${lean.detail}`);

  if (live.verdict === 'too_early') {
    return {
      state: 'too_early',
      reasons: [
        `${live.scored} of ${live.min_signals} live signals scored. With fewer, a short run of luck could decide the result.`,
      ],
      blockers,
    };
  }
  const reasons = EDGE_GATES.map(failed)
    .filter((g): g is QuantGate => Boolean(g))
    .map((g) => `${g.label}: no. ${g.detail}`);
  if (live.verdict === 'underperforming') reasons.push('The live hit rate is clearly below what the backtest predicts.');
  return { state: reasons.length ? 'not_significant' : 'paper_test', reasons, blockers };
}
