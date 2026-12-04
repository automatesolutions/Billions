import type { Metadata } from 'next';
import Link from 'next/link';
import { IconArrowRight } from '@tabler/icons-react';
import { pageOpenGraph } from '@/lib/metadata';
import { PageHead } from '@/components/ui/page-head';
import { QuantPicker, Tracked } from './quant-picker';

const title = 'Quant';
const description =
  'Pick a stock and an interval. See what the stacked model says for the next bar, how it was built, and whether its live signals are working.';

export const metadata: Metadata = { title, description, alternates: { canonical: '/quant' }, openGraph: pageOpenGraph(title, description, '/quant') };

export default function QuantHome() {
  return (
    <div className="flex flex-col gap-lg">
      <PageHead eyebrow="Quant strategy" title="Is the strategy working?">
        <p className="max-w-prose text-body-md">
          Pick a stock and how often you want a signal: every minute, hour, 4 hours or day. You get the action for the next
          bar, the checks behind it, the worked calculation, and a live record that scores every signal against what happened.
        </p>
      </PageHead>
      <QuantPicker />
      <Link
        href="/quant/slow-bad-news"
        className="group flex flex-col gap-xxs border border-hairline px-sm py-sm transition-colors duration-300 hover:border-ink"
      >
        <span className="text-caption-upper uppercase text-body">Weekly research · every NASDAQ stock</span>
        <span className="inline-flex items-center gap-xxs text-title-md text-ink">
          Slow bad news
          <IconArrowRight aria-hidden size={18} stroke={1.75} className="transition-transform duration-300 group-hover:translate-x-xxs" />
        </span>
        <span className="max-w-prose text-body-md">
          Do stocks that slide on many small down days keep falling behind? See the test after costs, its verdict, and this
          week&apos;s list.
        </span>
      </Link>
      <Tracked />
    </div>
  );
}
