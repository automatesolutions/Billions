import type { Metadata } from 'next';
import Link from 'next/link';
import { IconArrowLeft } from '@tabler/icons-react';
import { pageOpenGraph } from '@/lib/metadata';
import { ApiError, getSlowBadNews } from '@/lib/api';
import { PageHead } from '@/components/ui/page-head';
import { StateMessage } from '@/components/ui/state';
import { SlowBadNewsView } from './slow-bad-news-view';

const title = 'Slow bad news';
const description =
  'Do stocks that slide on many small down days keep falling behind? Ten years of NASDAQ stocks, tested after costs, with a weekly avoid list.';

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: '/quant/slow-bad-news' },
  openGraph: pageOpenGraph(title, description, '/quant/slow-bad-news'),
};

export default async function SlowBadNewsPage() {
  return (
    <div className="flex flex-col gap-lg">
      <PageHead eyebrow="Quant strategy" title="Slow bad news">
        <p className="max-w-prose text-body-md">
          People don&apos;t like to believe bad news, so they underreact when it arrives a little at a time. A stock that slides
          on many small down days may keep falling behind, while one that drops on a few big days gets noticed faster. We test
          that idea on 10 years of NASDAQ stocks, after costs, and say plainly whether it holds up.
        </p>
      </PageHead>
      <Link href="/quant" className="-mt-sm inline-flex min-h-lg items-center gap-xxs self-start text-nav uppercase text-body hover:text-ink">
        <IconArrowLeft aria-hidden size={18} stroke={1.75} />
        Back to Quant
      </Link>
      <Content />
    </div>
  );
}

async function Content() {
  try {
    const data = await getSlowBadNews();
    if (data.status !== 'ok') {
      return (
        <StateMessage kind="empty" title="No weekly run yet">
          The first run happens after the market closes, once a week. It downloads 10 years of daily prices, so check back after
          the next close.
        </StateMessage>
      );
    }
    return <SlowBadNewsView data={data} />;
  } catch (e) {
    return (
      <StateMessage kind="error" title="Results aren't available">
        {e instanceof ApiError ? e.message : 'Something went wrong. Try again.'}
      </StateMessage>
    );
  }
}
