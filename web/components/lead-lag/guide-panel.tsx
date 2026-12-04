'use client';

import { useState } from 'react';
import Link from 'next/link';
import { IconArrowRight, IconLock } from '@tabler/icons-react';
import { botHref, guideSettings, guideSteps, leadLagGuide } from '@/lib/lead-lag';
import { HONESTY, PAPER_CAVEAT, PAPER_ONLY, RISK_DEFAULTS, sizeOrder } from '@/lib/paper';
import { dateET } from '@/lib/format';
import { cn } from '@/lib/utils';
import type { LeadLagResult, MarketState } from '@/types/api';
import { buttonClass } from '@/components/ui/button';
import { PositionCalculator } from '@/components/position-calculator';
import { HonestyBanner } from '@/components/honesty-banner';

/** Step-by-step paper-trade guide for one pair, derived from the research and the bot's own rules. */
export function LeadLagGuidePanel({ result: r, market }: { result: LeadLagResult; market?: MarketState | null }) {
  const [allowShort, setAllowShort] = useState(false);
  const [max, setMax] = useState(String(RISK_DEFAULTS.max_position_dollars));
  const verdict = leadLagGuide(r, { marketOpen: market ? market.is_open : null, allowShort });
  const maxDollars = Number(max) > 0 ? Number(max) : RISK_DEFAULTS.max_position_dollars;
  const settings = guideSettings(r, { allowShort, maxDollars });
  const price = r.guide?.follower_price ?? null;
  const positionDollars = price ? sizeOrder(maxDollars, price).dollars : maxDollars;
  const steps = guideSteps(r, settings, positionDollars);
  const costPct = (r.guide?.cost.bps ?? 0) / 100;
  const lockedBecause = verdict.state !== 'paper_test' ? HONESTY[verdict.state].label : verdict.blockers[0];

  return (
    <section aria-labelledby="guide-title" className="flex flex-col gap-sm border-t border-hairline pt-md">
      <div className="flex flex-col gap-xxxs">
        <span className="text-caption-upper uppercase text-primary">{PAPER_ONLY}</span>
        <h3 id="guide-title" className="text-display-md text-ink">
          How to paper-trade {r.follower}
        </h3>
      </div>

      <HonestyBanner state={verdict.state} reasons={verdict.reasons} blockers={verdict.blockers} />

      <label className="flex items-center gap-xs text-body-md text-ink">
        <input type="checkbox" checked={allowShort} onChange={(e) => setAllowShort(e.target.checked)} className="size-xs accent-primary" />
        Include short trades on the leader&apos;s down moves (the bot&apos;s &ldquo;allow short&rdquo; setting)
      </label>

      <ol className="grid grid-cols-1 gap-sm md:grid-cols-2">
        {steps.map((step, i) => (
          <li key={step.title} className="flex gap-xs border-l-2 border-hairline pl-xs">
            <span aria-hidden className="tabular text-title-md text-primary">
              {String(i + 1).padStart(2, '0')}
            </span>
            <div className="flex flex-col gap-xxs">
              <h4 className="text-title-sm text-ink">{step.title}</h4>
              <ul className="flex flex-col gap-xxxs text-body-md">
                {step.lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
              {step.title === 'Position size' && (
                <PositionCalculator
                  max={max}
                  onMaxChange={setMax}
                  price={price}
                  stopPct={settings.stop_loss_pct}
                  costPct={costPct}
                  priceNote={r.guide ? `Using ${r.follower}'s last close in the research data, ${dateET(r.guide.price_date)}. Check the live price before you size.` : undefined}
                />
              )}
            </div>
          </li>
        ))}
      </ol>

      <div className="flex flex-col gap-xs border-t border-hairline pt-sm">
        {verdict.canTrade ? (
          <Link href={botHref(settings)} className={cn(buttonClass('primary'), 'self-start')}>
            Open the Bot page with these settings
            <IconArrowRight aria-hidden size={18} stroke={1.75} />
          </Link>
        ) : (
          <button type="button" disabled className={cn(buttonClass('outline'), 'self-start cursor-not-allowed opacity-60')}>
            <IconLock aria-hidden size={18} stroke={1.75} />
            Bot link off: {lockedBecause}
          </button>
        )}
        <p className="max-w-prose text-body-sm">
          {verdict.canTrade
            ? 'The Bot page opens with the same entry, exit, size, and risk settings listed above. Nothing starts until you press Start.'
            : verdict.state === 'paper_test'
              ? 'The link turns on when nothing above blocks it.'
              : "We don't link to the Bot page from this state, because there's no tested edge to paper-trade."}{' '}
          {PAPER_CAVEAT}
        </p>
      </div>
    </section>
  );
}
