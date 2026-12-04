'use client';

import { useState } from 'react';
import { guideNote, guideSteps, primaryOf, SUMMARY, type GuideMode } from '@/lib/slow-bad-news';
import { PAPER_CAVEAT, PAPER_ONLY } from '@/lib/paper';
import type { SlowBadNewsOk } from '@/types/api';
import { Field, Segmented } from '@/components/ui/field';
import { HonestyBanner } from '@/components/honesty-banner';

const DEFAULT_DOLLARS = 1000;

/** Manual paper guide for the weekly list. Avoid list by default, hedged paper-short only when you choose it. No Bot link. */
export function SlowBadNewsGuide({ data }: { data: SlowBadNewsOk }) {
  const [mode, setMode] = useState<GuideMode>('avoid');
  const [total, setTotal] = useState(String(DEFAULT_DOLLARS));
  const primary = primaryOf(data);
  const dollars = Number(total) > 0 ? Number(total) : DEFAULT_DOLLARS;
  const steps = guideSteps(data, mode, dollars);

  return (
    <section aria-labelledby="guide-title" className="flex flex-col gap-sm">
      <div className="flex flex-col gap-xxxs">
        <span className="text-caption-upper uppercase text-primary">{PAPER_ONLY}</span>
        <h2 id="guide-title" className="text-display-md text-ink">
          How to use the list with paper trades
        </h2>
      </div>

      <Segmented<GuideMode>
        legend="Use the list as"
        value={mode}
        onChange={setMode}
        options={[
          { value: 'avoid', label: 'Avoid list', note: 'Skip these before you paper-buy' },
          { value: 'short', label: 'Hedged paper-short', note: 'Short the list, buy SPY' },
        ]}
      />

      <HonestyBanner state={primary.verdict.state} reasons={primary.verdict.reasons} blockers={[]} summary={SUMMARY[primary.verdict.state]} />
      <p className="max-w-prose text-body-md text-ink">{guideNote(primary.verdict.state, mode)}</p>

      {mode === 'short' && (
        <Field
          label="Short side, total"
          suffix="$"
          type="number"
          min={0}
          step={100}
          value={total}
          onChange={setTotal}
          className="max-w-[220px]"
          hint="Paper dollars split across the list. The same total goes into SPY."
        />
      )}

      <ol className="grid grid-cols-1 gap-sm md:grid-cols-2">
        {steps.map((step, i) => (
          <li key={step.title} className="flex gap-xs border-l-2 border-hairline pl-xs">
            <span aria-hidden className="tabular text-title-md text-primary">
              {String(i + 1).padStart(2, '0')}
            </span>
            <div className="flex flex-col gap-xxs">
              <h3 className="text-title-sm text-ink">{step.title}</h3>
              <ul className="flex flex-col gap-xxxs text-body-md">
                {step.lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </div>
          </li>
        ))}
      </ol>

      <p className="max-w-prose border-t border-hairline pt-sm text-body-sm">
        This guide doesn&apos;t link to the Bot page. You place any paper order yourself in your Alpaca paper account, and
        nothing here places a real one. {PAPER_CAVEAT}
      </p>
    </section>
  );
}
