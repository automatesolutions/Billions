'use client';

import { useRef } from 'react';
import { coveringTicks, linear, pathFrom } from '@/lib/chart';
import { dateET, pct } from '@/lib/format';
import { pathCaption, pathCheck } from '@/lib/slow-bad-news';
import type { SlowBadNewsVariant } from '@/types/api';
import { useElementWidth } from '@/hooks/use-element-width';

const M = { top: 12, right: 16, bottom: 32, left: 52 };
const HEIGHT = 220;

function YAxis({ width, ticks, y, format }: { width: number; ticks: number[]; y: (v: number) => number; format: (v: number) => string }) {
  return (
    <g className="text-caption">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={M.left} x2={width - M.right} y1={y(t)} y2={y(t)} className={t === 0 ? 'stroke-body' : 'stroke-hairline'} strokeWidth={1} />
          <text x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end" className="fill-body">
            {format(t)}
          </text>
        </g>
      ))}
    </g>
  );
}

function Swatch({ className, dashed, label }: { className: string; dashed?: boolean; label: string }) {
  return (
    <span className="flex items-center gap-xxs">
      <span aria-hidden className={`h-0 w-xs border-t-2 ${dashed ? 'border-dashed' : ''} ${className}`} />
      {label}
    </span>
  );
}

/**
 * The group's average return minus the benchmark's, day by day after entry, on the newest months. A 95% band
 * around the average, and the break-even line a hedged short must fall below to cover its cost.
 */
export function SlidePathChart({ variant, costPct, benchmark }: { variant: SlowBadNewsVariant; costPct: number; benchmark: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  const points = variant.path.filter((p) => p.excess_pct !== null) as { day: number; excess_pct: number; low_pct: number | null; high_pct: number | null }[];
  const check = pathCheck(variant.path, costPct);
  const band = points.length > 1 && points.every((p) => p.low_pct != null && p.high_pct != null);
  const values = [...points.map((p) => p.excess_pct), ...(band ? points.flatMap((p) => [p.low_pct as number, p.high_pct as number]) : []), -costPct];
  const ticks = coveringTicks(Math.min(0, ...values), Math.max(0, ...values), 4);
  const lastDay = points.length ? points[points.length - 1].day : 1;
  const x = linear([0, lastDay], [M.left, Math.max(M.left + 1, width - M.right)]);
  const y = linear([ticks[0], ticks[ticks.length - 1]], [HEIGHT - M.bottom, M.top]);
  const dayTicks = [0, 5, 10, 15, 20].filter((d) => d <= lastDay);
  const against = benchmark === 'SPY' ? 'SPY' : 'the average stock';

  return (
    <figure ref={ref} className="flex flex-col gap-xxs">
      {width > 0 && points.length > 1 && (
        <svg width={width} height={HEIGHT} role="img" aria-label={`Average return of the group minus ${against} after entry, with a 95% band and the break-even line`}>
          <YAxis width={width} ticks={ticks} y={y} format={(v) => `${v}%`} />
          {dayTicks.map((d) => (
            <text key={d} x={x(d)} y={HEIGHT - 10} textAnchor="middle" className="fill-body text-caption">
              {d === 0 ? 'Entry' : `Day ${d}`}
            </text>
          ))}
          {band && (
            <path
              d={`${pathFrom(points.map((p) => [x(p.day), y(p.high_pct as number)]))}L${[...points]
                .reverse()
                .map((p) => `${x(p.day).toFixed(1)},${y(p.low_pct as number).toFixed(1)}`)
                .join('L')}Z`}
              className="fill-primary opacity-20"
            />
          )}
          <line x1={M.left} x2={width - M.right} y1={y(-costPct)} y2={y(-costPct)} className="stroke-info" strokeDasharray="6 4" strokeWidth={1.5} />
          <text x={width - M.right} y={y(-costPct) + 14} textAnchor="end" className="fill-info text-caption">
            Break-even after cost
          </text>
          <path d={pathFrom(points.map((p) => [x(p.day), y(p.excess_pct)]))} fill="none" className="stroke-primary" strokeWidth={2} />
        </svg>
      )}
      <figcaption className="flex flex-col gap-xxs text-caption">
        <span className="flex flex-wrap gap-sm">
          <Swatch className="border-primary" label={`Group minus ${against} (average)`} />
          {band && (
            <span className="flex items-center gap-xxs">
              <span aria-hidden className="h-xxs w-xs bg-primary opacity-20" /> 95% band for the average
            </span>
          )}
          <Swatch className="border-info" dashed label={`Break-even for the hedged short: ${pct(-costPct, 2)}`} />
        </span>
        <span>Below zero means the group fell behind. A hedged short makes money only below the break-even line.</span>
        <span className="text-body-sm text-ink">{pathCaption(check, costPct, benchmark)}</span>
      </figcaption>
    </figure>
  );
}

/** Net result of every month of the hedged paper-short, oldest first, with the newest months shaded. */
export function MonthlyChart({ variant }: { variant: SlowBadNewsVariant }) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  const months = variant.series.filter((s) => s.net_pct !== null) as { date: string; net_pct: number; size: number; out_of_sample: boolean }[];
  const values = months.map((m) => m.net_pct);
  const ticks = coveringTicks(Math.min(0, ...values), Math.max(0, ...values), 4);
  const y = linear([ticks[0], ticks[ticks.length - 1]], [HEIGHT - M.bottom, M.top]);
  const inner = Math.max(0, width - M.left - M.right);
  const slot = months.length ? inner / months.length : 0;
  const firstNew = months.findIndex((m) => m.out_of_sample);
  const years = months.filter((m, i) => i === 0 || m.date.slice(0, 4) !== months[i - 1].date.slice(0, 4));
  const yearStep = Math.max(1, Math.ceil(years.length / 6));

  return (
    <figure ref={ref} className="flex flex-col gap-xxs">
      {width > 0 && months.length > 0 && (
        <svg width={width} height={HEIGHT} role="img" aria-label="Net result of each month of the hedged paper-short, after costs">
          {firstNew >= 0 && (
            <rect x={M.left + firstNew * slot} width={inner - firstNew * slot} y={M.top} height={HEIGHT - M.bottom - M.top} className="fill-body opacity-10" />
          )}
          <YAxis width={width} ticks={ticks} y={y} format={(v) => `${v}%`} />
          {years
            .filter((_, i) => i % yearStep === 0)
            .map((m) => (
              <text key={m.date} x={M.left + months.indexOf(m) * slot} y={HEIGHT - 10} textAnchor="start" className="fill-body text-caption">
                {m.date.slice(0, 4)}
              </text>
            ))}
          {months.map((m, i) => (
            <rect
              key={m.date}
              x={M.left + i * slot + slot * 0.1}
              width={Math.max(1, slot * 0.8)}
              y={Math.min(y(m.net_pct), y(0))}
              height={Math.abs(y(0) - y(m.net_pct))}
              className={m.net_pct >= 0 ? 'fill-up' : 'fill-down'}
            >
              <title>{`${dateET(m.date)}: ${pct(m.net_pct, 2)} after costs, ${m.size} stocks`}</title>
            </rect>
          ))}
        </svg>
      )}
      <figcaption className="flex flex-col gap-xxs text-caption">
        <span className="flex flex-wrap gap-sm">
          <span className="flex items-center gap-xxs">
            <span aria-hidden className="size-xs bg-up" /> Month made money
          </span>
          <span className="flex items-center gap-xxs">
            <span aria-hidden className="size-xs bg-down" /> Month lost money
          </span>
          {firstNew >= 0 && (
            <span className="flex items-center gap-xxs">
              <span aria-hidden className="size-xs bg-body opacity-10" /> Newest months, used for the verdict
            </span>
          )}
        </span>
        <span>Each bar is one month of the hedged paper-short after costs, dated by the day the group was picked.</span>
      </figcaption>
    </figure>
  );
}
