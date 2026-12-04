import type { Metadata } from 'next';
import { pageOpenGraph } from '@/lib/metadata';
import { PageHead } from '@/components/ui/page-head';
import { InstallView } from './install-view';

const title = 'Install the app';
const description = 'Add BILLIONS to the home screen of your iPhone or Android phone. It opens full screen, like an app.';

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: '/install' },
  openGraph: pageOpenGraph(title, description, '/install'),
};

export default function InstallPage() {
  return (
    <div className="flex flex-col gap-lg">
      <PageHead eyebrow="iPhone and Android" title="Install the app">
        <p className="max-w-prose text-body-md">
          Add BILLIONS to your home screen and open it with one tap. It runs full screen, without the browser bar, and shows
          the same data as the website.
        </p>
      </PageHead>
      <InstallView />
    </div>
  );
}
