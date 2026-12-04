'use client';

import { useMemo, useState, type ReactNode } from 'react';
import Link from 'next/link';
import { chanceText } from '@/lib/lead-lag';
import { compactDollars, dateET, money, pct } from '@/lib/format';
import {
  avoidedText,
  beatsRandomText,
  fdrText,
  GROUP_MEANS,
  GROUP_NAME,
  intervalText,
  monthText,
  orderedVariants,
  primaryOf,
  slideText,
  SUMMARY,
  variantName,
  VERDICT,
} from '@/lib/slow-bad-news';
import { cn } from '@/lib/utils';
import type { SlowBadNewsOk, SlowBadNewsVariant } from '@/types/api';
import { Panel } from '@/components/ui/panel';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Field, Stat } from '@/components/ui/field';
import { DefinitionList } from '@/components/ui/definition';
import { HonestyBanner } from '@/components/honesty-banner';
import { MonthlyChart, SlidePathChart } from '@/components/charts/slow-bad-news-charts';
import { SlowBadNewsGuide } from '@/components/slow-bad-news/guide-panel';

export function SlowBadNewsView({ data }: { data: SlowBadNewsOk }) {
  const [chosen, setChosen] = useState(data.primary);
  const variant = data.variants.find((v) => v.key === chosen) ?? primaryOf(data);

  return (
    <div className="flex flex-col gap-md">
      <div className="flex max-w-prose flex-col gap-xxs border-l-2 border-info pl-xs text-body-md">
        <p>
          Every number here is measured on past prices, so it can&apos;t promise future results. The stock list is today&apos;s
          NASDAQ, so stocks delisted in the last 10 years are missing. Some fell further before they left, and some were bought
          out at a premium, so treat every number as approximate.
        </p>
      </div>
      <MainTest data={data} />
      <VersionsPanel data={data} chosen={chosen} onChoose={setChosen} />
      <Panel id="charts" label={variantName(variant)} title="What happened after the list came out">
        <div className="flex flex-col gap-md">
          <VersionSelect data={data} value={chosen} onChange={setChosen} />
          <div className="grid grid-cols-1 gap-md lg:grid-cols-2">
            <ChartBlock title={`Average path on the newest ${variant.out_of_sample.periods} months`}>
              <SlidePathChart variant={variant} costPct={data.costs.per_period_pct} benchmark={data.benchmark} />
            </ChartBlock>
            <ChartBlock title="Every month, after costs">
              <MonthlyChart variant={variant} />
            </ChartBlock>
          </div>
        </div>
      </Panel>
      <TodayPanel data={data} />
      <Panel id="guide">
        <SlowBadNewsGuide data={data} />
      </Panel>
    </div>
  );
}

// ---------------------------------------------------------------- main test

function MainTest({ data }: { data: SlowBadNewsOk }) {
  const v = primaryOf(data);
  const oos = v.out_of_sample;
  return (
    <Panel
      id="verdict"
      label="Main test, set before we looked at the data"
      title={variantName(v)}
      action={<Badge dot={VERDICT[v.verdict.state].dot}>{VERDICT[v.verdict.state].label}</Badge>}
    >
      <div className="flex flex-col gap-md">
        <p className="text-body-sm">
          Prices from {dateET(data.history_start)} to {dateET(data.price_date)}, {data.symbols.toLocaleString('en-US')} stocks,
          against {data.benchmark}. Updated once a week after the close.
          {data.computed_at && <> Last run {dateET(data.computed_at)}.</>}
        </p>
        <HonestyBanner state={v.verdict.state} reasons={v.verdict.reasons} blockers={[]} summary={SUMMARY[v.verdict.state]} />
        <div className="grid grid-cols-1 gap-md sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Net a month, newest months" value={monthText(oos)} define="sbn.net" />
          <Stat label="95% interval" value={intervalText(oos)} define="sbn.interval" />
          <Stat label="Net a month, older months" value={monthText(v.in_sample)} define="sbn.inSample" />
          <Stat label="Avoid-list result, newest months" value={avoidedText(oos)} define="sbn.avoided" />
          <Stat label="Chance it is luck" value={chanceText(oos.p_value)} define="sbn.pValue" />
          <Stat label="Beats random" value={beatsRandomText(oos.beats_random)} define="sbn.beatsRandom" />
          <Stat label="After correction" value={fdrText(v)} define="sbn.fdr" />
          <Stat label="Stocks a month" value={oos.avg_size == null ? '—' : `About ${Math.round(oos.avg_size)}`} />
        </div>
      </div>
    </Panel>
  );
}

// ---------------------------------------------------------------- every version

function VersionsPanel({ data, chosen, onChoose }: { data: SlowBadNewsOk; chosen: string; onChoose: (key: string) => void }) {
  const rows = orderedVariants(data.variants);
  return (
    <Panel id="versions" label={`${data.variants.length} versions, judged together`} title="Slow slides against sudden drops">
      <div className="flex flex-col gap-sm overflow-x-auto">
        <p className="max-w-prose text-body-md">
          If the idea is right, slow slides should fall behind more than sudden drops. We tested both, plus all losers together,
          over 3 and 6 months. Every version faces the same checks and the same correction.
        </p>
        <DefinitionList title="What these columns mean" ids={['sbn.group', 'sbn.inSample', 'sbn.outOfSample', 'sbn.net', 'sbn.pValue', 'sbn.beatsRandom', 'sbn.verdict']} />
        <table className="w-full min-w-[900px] border-collapse text-left">
          <caption className="sr-only">Every version of the test, the main test first. Select a version to chart it.</caption>
          <thead>
            <tr className="border-b border-hairline text-caption-upper uppercase text-body">
              <th scope="col" className="py-xs pr-xs font-normal">Version</th>
              <th scope="col" className="py-xs pr-xs text-right font-normal">Older months</th>
              <th scope="col" className="py-xs pr-xs text-right font-normal">Newest months</th>
              <th scope="col" className="py-xs pr-xs text-right font-normal">95% interval</th>
              <th scope="col" className="py-xs pr-xs text-right font-normal">Chance it is luck</th>
              <th scope="col" className="py-xs pr-xs text-right font-normal">Beats random</th>
              <th scope="col" className="py-xs pr-xs font-normal">Verdict</th>
            </tr>
          </thead>
          <tbody className="text-body-md">
            {rows.map((v) => (
              <tr key={v.key} className={cn('border-b border-hairline transition-colors duration-300 hover:bg-elevated', chosen === v.key && 'bg-elevated')}>
                <td className="py-xs pr-xs">
                  <button type="button" onClick={() => onChoose(v.key)} className="flex flex-col items-start text-left">
                    <span className="text-title-sm text-ink underline-offset-4 hover:underline">{variantName(v)}</span>
                    <span className="text-caption text-body">{v.primary ? 'Main test. ' : ''}{GROUP_MEANS[v.group]}</span>
                  </button>
                </td>
                <td className="py-xs pr-xs text-right tabular">{monthText(v.in_sample)}</td>
                <td className="py-xs pr-xs text-right tabular text-ink">{monthText(v.out_of_sample)}</td>
                <td className="py-xs pr-xs text-right tabular">{intervalText(v.out_of_sample)}</td>
                <td className="py-xs pr-xs text-right tabular">{chanceText(v.out_of_sample.p_value)}</td>
                <td className="py-xs pr-xs text-right tabular">{beatsRandomText(v.out_of_sample.beats_random)}</td>
                <td className="py-xs pr-xs">
                  <Badge dot={VERDICT[v.verdict.state].dot}>{VERDICT[v.verdict.state].label}</Badge>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="max-w-prose text-body-sm">
          Net a month is the hedged paper-short after {data.costs.per_period_pct.toFixed(2)}% in costs. The verdict is judged on
          the newest months only.
        </p>
      </div>
    </Panel>
  );
}

function VersionSelect({ data, value, onChange }: { data: SlowBadNewsOk; value: string; onChange: (key: string) => void }) {
  return (
    <label className="flex max-w-[320px] flex-col gap-xxxs text-caption-upper uppercase text-body">
      Version to chart
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-lg rounded-none border border-hairline bg-canvas px-xs text-body-md normal-case tracking-normal text-ink"
      >
        {orderedVariants(data.variants).map((v: SlowBadNewsVariant) => (
          <option key={v.key} value={v.key}>
            {variantName(v)}
            {v.primary ? ' (main test)' : ''}
          </option>
        ))}
      </select>
    </label>
  );
}

function ChartBlock({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-xs">
      <h3 className="text-caption-upper uppercase text-body">{title}</h3>
      {children}
    </section>
  );
}

// ---------------------------------------------------------------- today's list

const FIRST_ROWS = 25;

function TodayPanel({ data }: { data: SlowBadNewsOk }) {
  const [showAll, setShowAll] = useState(false);
  const [query, setQuery] = useState('');
  const [expanded, setExpanded] = useState(false);
  const slowCount = data.today.filter((r) => r.group === 'slow').length;
  const rows = useMemo(() => {
    const q = query.trim().toUpperCase();
    return data.today.filter((r) => (showAll || r.group === 'slow') && (!q || r.ticker.includes(q)));
  }, [data.today, showAll, query]);

  return (
    <Panel
      id="today"
      label={`As of the close on ${dateET(data.price_date)}`}
      title={`Today's slow-slide list: ${slowCount} stocks`}
      action={
        <div className="flex flex-wrap items-end gap-xs">
          <Field label="Filter" value={query} onChange={setQuery} placeholder="Ticker" className="w-[140px]" />
          <label className="flex min-h-lg items-center gap-xs text-body-md text-ink">
            <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} className="size-xs accent-primary" />
            Show sudden drops too
          </label>
        </div>
      }
    >
      {data.today.length === 0 ? (
        <p className="text-body-md">No stock passes the screens and the loser cut today.</p>
      ) : (
        <div className="flex flex-col gap-sm overflow-x-auto">
          <p className="max-w-prose text-body-md">
            The biggest 3-month losers that pass our price and volume screens, steadiest slide first. A flag to look closer before
            you paper-buy, not a forecast for any one stock.
          </p>
          <DefinitionList title="What these columns mean" ids={['sbn.pastReturn', 'sbn.slideScore', 'sbn.group']} />
          <table className="w-full min-w-[640px] border-collapse text-left">
            <caption className="sr-only">Today&apos;s losers, steadiest slide first. Select a ticker to open its Quant page.</caption>
            <thead>
              <tr className="border-b border-hairline text-caption-upper uppercase text-body">
                <th scope="col" className="py-xs pr-xs font-normal">Ticker</th>
                <th scope="col" className="py-xs pr-xs font-normal">Group</th>
                <th scope="col" className="py-xs pr-xs text-right font-normal">3-month return</th>
                <th scope="col" className="py-xs pr-xs text-right font-normal">Slide score</th>
                <th scope="col" className="py-xs pr-xs text-right font-normal">Last close</th>
                <th scope="col" className="py-xs pr-xs text-right font-normal">Traded a day</th>
              </tr>
            </thead>
            <tbody className="text-body-md">
              {(expanded ? rows : rows.slice(0, FIRST_ROWS)).map((r) => (
                <tr key={r.ticker} className="border-b border-hairline transition-colors duration-300 hover:bg-elevated">
                  <td className="py-xs pr-xs">
                    <Link href={`/quant/${r.ticker}?interval=1d`} className="text-title-sm text-ink underline-offset-4 hover:underline">
                      {r.ticker}
                    </Link>
                  </td>
                  <td className="py-xs pr-xs">
                    <Badge dot={r.group === 'slow' ? 'down' : 'muted'}>{GROUP_NAME[r.group]}</Badge>
                  </td>
                  <td className="py-xs pr-xs text-right tabular text-down">{pct(r.past_return_pct, 1)}</td>
                  <td className="py-xs pr-xs text-right tabular text-ink">{slideText(r.id)}</td>
                  <td className="py-xs pr-xs text-right tabular">{money(r.price)}</td>
                  <td className="py-xs pr-xs text-right tabular">{compactDollars(r.dollar_volume)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && <p className="py-sm text-body-md">No stocks match this filter.</p>}
          {rows.length > FIRST_ROWS && (
            <Button variant="outline" className="self-start" onClick={() => setExpanded((e) => !e)}>
              {expanded ? `Show the first ${FIRST_ROWS}` : `Show all ${rows.length} stocks`}
            </Button>
          )}
        </div>
      )}
    </Panel>
  );
}
