'use client';

import { useRef, type ReactNode } from 'react';
import { coveringTicks, linear, pathFrom } from '@/lib/chart';
import { costCheck, eventCaption, lagLabel, relationshipCaption, type PathPoint } from '@/lib/lead-lag-chart';
import { useElementWidth } from '@/hooks/use-element-width';

const M = { top: 12, right: 16, bottom: 32, left: 52 };
const HEIGHT = 220;

function Axes({
  width,
  yTicks,
  y,
  yFormat,
  xLabels,
}: {
  width: number;
  yTicks: number[];
  y: (v: number) => number;
  yFormat: (v: number) => string;
  xLabels: { x: number; text: string }[];
}) {
  return (
    <g className="text-caption" fill="currentColor">
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={M.left} x2={width - M.right} y1={y(t)} y2={y(t)} className="stroke-hairline" strokeWidth={1} />
          <text x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end" className="fill-body">
            {yFormat(t)}
          </text>
        </g>
      ))}
      {xLabels.map((l) => (
        <text key={`${l.x}-${l.text}`} x={l.x} y={HEIGHT - 10} textAnchor="middle" className="fill-body">
          {l.text}
        </text>
      ))}
    </g>
  );
}

/** SVG text split into one line per sentence. */
function Lines({ text, x }: { text: string; x: number }) {
  const parts = text.split(/(?<=\.) /);
  return (
    <>
      {parts.map((part, i) => (
        <tspan key={part} x={x} dy={i ? 14 : 0}>
          {part}
        </tspan>
      ))}
    </>
  );
}

const asSentence = (text: string) => (text.endsWith('.') ? text : `${text}.`);

function secondsLabel(s: number) {
  return Math.abs(s) >= 60 ? `${s / 60}m` : `${s}s`;
}

function Swatch({ className, dashed, label }: { className: string; dashed?: boolean; label: string }) {
  return (
    <span className="flex items-center gap-xxs">
      <span aria-hidden className={`h-0 w-xs border-t-2 ${dashed ? 'border-dashed' : ''} ${className}`} />
      {label}
    </span>
  );
}

/** Two lines over time offsets, with dashed vertical markers. Shared by the event-study and example charts. */
function OffsetLines({
  width,
  points,
  extra = [],
  markers,
  children,
  label,
}: {
  width: number;
  points: { offset_seconds: number; leader_pct: number; follower_pct: number }[];
  extra?: number[];
  markers: { at: number; text: string; className: string }[];
  children?: (x: (v: number) => number, y: (v: number) => number) => ReactNode;
  label: string;
}) {
  const xs = points.map((p) => p.offset_seconds);
  const values = [...points.flatMap((p) => [p.leader_pct, p.follower_pct]), ...extra];
  const yTicks = coveringTicks(Math.min(0, ...values), Math.max(0, ...values), 4);
  const x = linear([xs[0], xs[xs.length - 1]], [M.left, Math.max(M.left + 1, width - M.right)]);
  const y = linear([yTicks[0], yTicks[yTicks.length - 1]], [HEIGHT - M.bottom, M.top]);
  const step = Math.max(1, Math.ceil(points.length / 6));
  const labels = points.filter((_, i) => i % step === 0).map((p) => ({ x: x(p.offset_seconds), text: secondsLabel(p.offset_seconds) }));
  return (
    <svg width={width} height={HEIGHT} role="img" aria-label={label}>
      <Axes width={width} yTicks={yTicks} y={y} yFormat={(v) => `${v}%`} xLabels={labels} />
      {children?.(x, y)}
      {markers.map((m, i) => (
        <g key={`${m.at}-${m.text}`}>
          <line x1={x(m.at)} x2={x(m.at)} y1={M.top} y2={HEIGHT - M.bottom} className={m.className} strokeDasharray="3 3" />
          <text
            x={x(m.at) + (x(m.at) > width / 2 ? -4 : 4)}
            y={M.top + 10 + i * 14}
            textAnchor={x(m.at) > width / 2 ? 'end' : 'start'}
            className={`text-caption ${m.className.replace('stroke-', 'fill-')}`}
          >
            <Lines text={m.text} x={x(m.at) + (x(m.at) > width / 2 ? -4 : 4)} />
          </text>
        </g>
      ))}
      <path d={pathFrom(points.map((p) => [x(p.offset_seconds), y(p.leader_pct)]))} fill="none" className="stroke-ink" strokeWidth={2} />
      <path d={pathFrom(points.map((p) => [x(p.offset_seconds), y(p.follower_pct)]))} fill="none" className="stroke-primary" strokeWidth={2} />
    </svg>
  );
}

/**
 * Average leader and follower move around signal events (direction-adjusted, percent from the event), with a 95% band
 * around the follower's average and the break-even line for a one-bar-late entry after the round-trip cost.
 */
export function EventPathChart({
  points,
  costPct = null,
  delaySeconds,
}: {
  points: (PathPoint & { leader_pct: number })[];
  costPct?: number | null;
  delaySeconds?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  if (!points.length) return null;
  const delay = delaySeconds ?? points[1]?.offset_seconds - points[0]?.offset_seconds;
  const check = costPct === null ? null : costCheck(points, delay, costPct);
  const band = points.every((p) => p.follower_low != null && p.follower_high != null);
  const extra = [
    ...(band ? points.flatMap((p) => [p.follower_low as number, p.follower_high as number]) : []),
    ...(check ? [check.breakEven] : []),
  ];
  const last = points[points.length - 1].offset_seconds;
  const markers = [{ at: 0, text: "Leader's signal", className: 'stroke-body' }];
  if (check) markers.push({ at: check.entryOffset, text: 'Earliest entry', className: 'stroke-info' });
  return (
    <figure ref={ref} className="flex flex-col gap-xxs">
      {width > 0 && (
        <OffsetLines
          width={width}
          points={points}
          extra={extra}
          markers={markers}
          label="Average leader and follower move around signal events, with a 95% band and a break-even line"
        >
          {(x, y) => (
            <>
              {band && (
                <path
                  d={`${pathFrom(points.map((p) => [x(p.offset_seconds), y(p.follower_high as number)]))}L${[...points]
                    .reverse()
                    .map((p) => `${x(p.offset_seconds).toFixed(1)},${y(p.follower_low as number).toFixed(1)}`)
                    .join('L')}Z`}
                  className="fill-primary opacity-20"
                />
              )}
              {check && (
                <g>
                  <line x1={x(check.entryOffset)} x2={x(last)} y1={y(check.breakEven)} y2={y(check.breakEven)} className="stroke-info" strokeDasharray="6 4" strokeWidth={1.5} />
                  <text x={x(last)} y={y(check.breakEven) - 4} textAnchor="end" className="fill-info text-caption">
                    Break-even after cost
                  </text>
                </g>
              )}
            </>
          )}
        </OffsetLines>
      )}
      <figcaption className="flex flex-col gap-xxs text-caption">
        <span className="flex flex-wrap gap-sm">
          <Swatch className="border-ink" label="Leader" />
          <Swatch className="border-primary" label="Follower (average)" />
          {band && (
            <span className="flex items-center gap-xxs">
              <span aria-hidden className="h-xxs w-xs bg-primary opacity-20" /> 95% band for the average
            </span>
          )}
          {check && <Swatch className="border-info" dashed label="Break-even: one bar late, plus the cost" />}
        </span>
        <span>Time 0 is the leader&apos;s signal. Moves are in the leader&apos;s direction.</span>
        <span className="text-body-sm text-ink">{eventCaption(check, costPct)}</span>
      </figcaption>
    </figure>
  );
}

/** Correlation of the leader's move with the follower's move at each lag, with the noise band and the measured lag. */
export function RelationshipChart({
  xcorr,
  noiseBand,
  lagSeconds,
  barSeconds,
}: {
  xcorr: { lag_seconds: number; corr: number | null }[];
  noiseBand?: number | null;
  lagSeconds: number | null;
  barSeconds: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  const bars = xcorr.filter((b) => b.corr !== null) as { lag_seconds: number; corr: number }[];
  if (!bars.length) return null;
  const values = [...bars.map((b) => b.corr), ...(noiseBand ? [noiseBand, -noiseBand] : [])];
  const yTicks = coveringTicks(Math.min(0, ...values), Math.max(0, ...values), 4);
  const y = linear([yTicks[0], yTicks[yTicks.length - 1]], [HEIGHT - M.bottom, M.top]);
  const inner = Math.max(0, width - M.left - M.right);
  const slot = inner / bars.length;
  const xOf = (i: number) => M.left + i * slot + slot / 2;
  const lagIndex = bars.findIndex((b) => b.lag_seconds === lagSeconds);
  const step = Math.max(1, Math.ceil(bars.length / 8));
  const label = lagLabel(lagSeconds, barSeconds);
  return (
    <figure ref={ref} className="flex flex-col gap-xxs">
      {width > 0 && (
        <svg width={width} height={HEIGHT} role="img" aria-label={`Correlation by lag. ${asSentence(label)}`}>
          <Axes
            width={width}
            yTicks={yTicks}
            y={y}
            yFormat={(v) => v.toFixed(2)}
            xLabels={bars.filter((_, i) => i % step === 0).map((b) => ({ x: xOf(bars.indexOf(b)), text: secondsLabel(b.lag_seconds) }))}
          />
          {noiseBand != null && (
            <rect x={M.left} width={inner} y={y(noiseBand)} height={Math.max(0, y(-noiseBand) - y(noiseBand))} className="fill-body opacity-15" />
          )}
          {bars.map((b, i) => (
            <rect
              key={b.lag_seconds}
              x={M.left + i * slot + slot * 0.15}
              width={Math.max(1, slot * 0.7)}
              y={Math.min(y(b.corr), y(0))}
              height={Math.abs(y(0) - y(b.corr))}
              className={b.lag_seconds > 0 ? 'fill-primary' : 'fill-muted'}
            >
              <title>{`${secondsLabel(b.lag_seconds)}: ${b.corr.toFixed(3)}`}</title>
            </rect>
          ))}
          {lagIndex >= 0 && (
            <g>
              <line x1={xOf(lagIndex)} x2={xOf(lagIndex)} y1={M.top} y2={HEIGHT - M.bottom} className="stroke-ink" strokeDasharray="3 3" />
              <text
                x={xOf(lagIndex) + (xOf(lagIndex) > width / 2 ? -4 : 4)}
                y={M.top + 10}
                textAnchor={xOf(lagIndex) > width / 2 ? 'end' : 'start'}
                className="fill-ink text-caption"
              >
                <Lines text={label} x={xOf(lagIndex) + (xOf(lagIndex) > width / 2 ? -4 : 4)} />
              </text>
            </g>
          )}
        </svg>
      )}
      <figcaption className="flex flex-col gap-xxs text-caption">
        <span className="flex flex-wrap gap-sm">
          <span className="flex items-center gap-xxs">
            <span aria-hidden className="size-xs bg-primary" /> Leader first
          </span>
          <span className="flex items-center gap-xxs">
            <span aria-hidden className="size-xs bg-muted" /> Follower first
          </span>
          {noiseBand != null && (
            <span className="flex items-center gap-xxs">
              <span aria-hidden className="size-xs bg-body opacity-15" /> Noise
            </span>
          )}
        </span>
        <span>{relationshipCaption(lagSeconds, noiseBand)}</span>
        {lagIndex < 0 && <span className="text-body-sm text-ink">{asSentence(label)}</span>}
      </figcaption>
    </figure>
  );
}

/** One typical event (median follower move, newest days): both tickers' moves with the measured lag marked. */
export function ExampleEventChart({
  event,
  lagSeconds,
  barSeconds,
  when,
}: {
  event: { points: { offset_seconds: number; leader_pct: number; follower_pct: number }[]; leader_move_pct: number; follower_move_pct: number };
  lagSeconds: number | null;
  barSeconds: number;
  when: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  const label = lagLabel(lagSeconds, barSeconds);
  const markers = [{ at: 0, text: "Leader's signal", className: 'stroke-body' }];
  if (lagSeconds != null && lagSeconds <= event.points[event.points.length - 1].offset_seconds)
    markers.push({ at: lagSeconds, text: label, className: 'stroke-ink' });
  return (
    <figure ref={ref} className="flex flex-col gap-xxs">
      {width > 0 && event.points.length > 1 && (
        <OffsetLines width={width} points={event.points} markers={markers} label={`One typical event. ${asSentence(label)}`} />
      )}
      <figcaption className="flex flex-col gap-xxs text-caption">
        <span className="flex flex-wrap gap-sm">
          <Swatch className="border-ink" label="Leader" />
          <Swatch className="border-primary" label="Follower" />
        </span>
        <span>
          A typical event from the newest days ({when}): the one with the median follower move, not the best one. Moves are in
          the leader&apos;s direction.
        </span>
        {(lagSeconds == null || lagSeconds <= barSeconds) && <span className="text-body-sm text-ink">{asSentence(label)}</span>}
      </figcaption>
    </figure>
  );
}

/** Bars with a label under each, values 0..max. */
export function BarChart({
  bars,
  format,
  label,
  reference,
}: {
  bars: { key: string; label: string; value: number | null; note?: string }[];
  format: (v: number) => string;
  label: string;
  reference?: { value: number; text: string };
}) {
  const ref = useRef<HTMLDivElement>(null);
  const width = useElementWidth(ref);
  const values = bars.map((b) => b.value ?? 0);
  const yTicks = coveringTicks(0, Math.max(reference?.value ?? 0, ...values, 1e-9), 4);
  const top = yTicks[yTicks.length - 1] || 1;
  const y = linear([0, top], [HEIGHT - M.bottom, M.top]);
  const inner = Math.max(0, width - M.left - M.right);
  const slot = bars.length ? inner / bars.length : 0;
  const step = Math.max(1, Math.ceil(bars.length / 8));
  return (
    <div ref={ref}>
      {width > 0 && bars.length > 0 && (
        <svg width={width} height={HEIGHT} role="img" aria-label={label}>
          <Axes
            width={width}
            yTicks={yTicks}
            y={y}
            yFormat={format}
            xLabels={bars.filter((_, i) => i % step === 0).map((b) => ({ x: M.left + bars.indexOf(b) * slot + slot / 2, text: b.label }))}
          />
          {bars.map((b, i) =>
            b.value == null ? null : (
              <rect
                key={b.key}
                x={M.left + i * slot + slot * 0.15}
                width={Math.max(1, slot * 0.7)}
                y={y(b.value)}
                height={Math.max(0, y(0) - y(b.value))}
                className="fill-primary"
              >
                <title>{`${b.label}: ${format(b.value)}${b.note ? ` (${b.note})` : ''}`}</title>
              </rect>
            ),
          )}
          {reference && (
            <g>
              <line x1={M.left} x2={width - M.right} y1={y(reference.value)} y2={y(reference.value)} className="stroke-info" strokeDasharray="4 4" />
              <text x={width - M.right} y={y(reference.value) - 4} textAnchor="end" className="fill-info text-caption">
                {reference.text}
              </text>
            </g>
          )}
        </svg>
      )}
    </div>
  );
}
