import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';
import type { DefinitionId } from '@/lib/definitions';
import { Meaning } from '@/components/ui/definition';

/** Ferrari spec-cell: big number, uppercase caption, optional plain-language note, optional definition. */
export function Metric({
  label,
  value,
  note,
  define,
  className,
}: {
  label: string;
  value: ReactNode;
  note?: ReactNode;
  define?: DefinitionId;
  className?: string;
}) {
  return (
    <div data-reveal className={cn('flex flex-col gap-xxxs', className)}>
      <dt className="text-caption-upper uppercase text-body">{label}</dt>
      <dd className="text-display-md text-ink">{value}</dd>
      {note && <dd className="text-body-sm text-body">{note}</dd>}
      {define && <Meaning id={define} as="dd" />}
    </div>
  );
}
