import { IconAlertTriangle, IconCircleCheck, IconClock } from '@tabler/icons-react';
import { HONESTY } from '@/lib/paper';
import { cn } from '@/lib/utils';

const ICON = { too_early: IconClock, not_significant: IconAlertTriangle, paper_test: IconCircleCheck } as const;

/** Honesty state with its reasons. Shared look for the lead-lag and Quant guides. */
export function HonestyBanner({
  state,
  reasons,
  blockers,
  summary,
}: {
  state: keyof typeof HONESTY;
  reasons: string[];
  blockers: string[];
  /** Replaces the shared summary when a strategy needs its own wording. */
  summary?: string;
}) {
  const h = HONESTY[state];
  const Icon = ICON[state];
  const stayOut = state !== 'paper_test' || blockers.length > 0;
  return (
    <div
      role="status"
      className={cn(
        'flex items-start gap-xs border-l-2 pl-xs',
        h.tone === 'up' ? 'border-up' : h.tone === 'down' ? 'border-down' : 'border-hairline',
      )}
    >
      <Icon
        aria-hidden
        size={24}
        stroke={1.5}
        className={cn('mt-px shrink-0', h.tone === 'up' ? 'text-up' : h.tone === 'down' ? 'text-down' : 'text-body')}
      />
      <div className="flex max-w-prose flex-col gap-xxs">
        <p className="text-title-md text-ink">{h.label}</p>
        <p className="text-body-md">{summary ?? h.summary}</p>
        {stayOut && <p className="text-title-sm text-ink">Don&apos;t paper-trade this now.</p>}
        {reasons.length + blockers.length > 0 && (
          <ul className="flex list-disc flex-col gap-xxxs pl-sm text-body-md">
            {[...reasons, ...blockers].map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
