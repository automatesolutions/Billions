import Link from 'next/link';
import { definition, methodologyHref, type DefinitionId } from '@/lib/definitions';
import { cn } from '@/lib/utils';

/**
 * One-line meaning under a number's label. "More" opens what the number doesn't mean and a link to the
 * methodology, in place, so the reader never leaves the number. Native <details>: no script, keyboard ready.
 */
export function Meaning({ id, as: Tag = 'div', className }: { id: DefinitionId; as?: 'div' | 'dd'; className?: string }) {
  const d = definition(id);
  return (
    <Tag className={cn('flex flex-col gap-xxxs text-caption text-body', className)}>
      <span>{d.means}</span>
      <details className="group">
        <summary className="w-fit cursor-pointer list-none text-caption-upper uppercase hover:text-ink [&::-webkit-details-marker]:hidden">
          <span className="group-open:hidden">More</span>
          <span className="hidden group-open:inline">Less</span>
        </summary>
        <span className="mt-xxxs flex flex-col gap-xxxs">
          {d.notMeans && <span>{d.notMeans}</span>}
          <Link href={methodologyHref(id)} className="w-fit text-ink underline underline-offset-4 hover:text-primary">
            How we measure this
          </Link>
        </span>
      </details>
    </Tag>
  );
}

/** Both sentences for a set of terms, for table legends where a line under each header won't fit. */
export function DefinitionList({ ids, title, open = false }: { ids: DefinitionId[]; title: string; open?: boolean }) {
  return (
    <details open={open} className="group border-l-2 border-hairline pl-xs">
      <summary className="w-fit cursor-pointer text-caption-upper uppercase text-body hover:text-ink">{title}</summary>
      <dl className="mt-xs grid gap-xs text-body-sm sm:grid-cols-2">
        {ids.map((id) => {
          const d = definition(id);
          return (
            <div key={id} className="flex flex-col gap-xxxs">
              <dt className="text-title-sm text-ink">{d.term}</dt>
              <dd>
                {d.means} {d.notMeans}{' '}
                <Link href={methodologyHref(id)} className="text-ink underline underline-offset-4 hover:text-primary">
                  More
                </Link>
              </dd>
            </div>
          );
        })}
      </dl>
    </details>
  );
}
