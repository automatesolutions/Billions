'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { IconArrowRight } from '@tabler/icons-react';
import { getSlowBadNewsStock } from '@/lib/api';
import { stockLine } from '@/lib/slow-bad-news';
import { dateET } from '@/lib/format';
import { cn } from '@/lib/utils';
import type { SlowBadNewsStock } from '@/types/api';

/** One line on a stock's Quant page: is it on this week's slow-slide list? Hidden if the API can't answer. */
export function SlowSlideNote({ ticker }: { ticker: string }) {
  const [status, setStatus] = useState<SlowBadNewsStock | null>(null);
  useEffect(() => {
    let live = true;
    getSlowBadNewsStock(ticker)
      .then((s) => live && setStatus(s))
      .catch(() => live && setStatus(null));
    return () => {
      live = false;
    };
  }, [ticker]);
  if (!status) return null;
  const line = stockLine(status);
  return (
    <section
      aria-labelledby="slow-slide-title"
      className={cn('flex flex-col gap-xxs border-l-2 pl-xs', line.tone === 'down' ? 'border-down' : 'border-hairline')}
    >
      <p className="text-caption-upper uppercase text-body">
        Slow bad news{status.status === 'ok' && ` · as of ${dateET(status.price_date)}`}
      </p>
      <h2 id="slow-slide-title" className="text-title-sm text-ink">
        {line.title}
      </h2>
      <p className="max-w-prose text-body-md">{line.body}</p>
      <Link href="/quant/slow-bad-news" className="inline-flex items-center gap-xxs self-start text-button uppercase text-ink hover:underline">
        See the test and the list
        <IconArrowRight aria-hidden size={18} stroke={1.75} />
      </Link>
    </section>
  );
}
