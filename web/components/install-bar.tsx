'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';
import { DISMISS_KEY, shouldOfferInstall } from '@/lib/install';
import { useInstall } from '@/lib/use-install';
import { Button, buttonClass } from './ui/button';

/** Slim bar at the bottom of a phone screen that offers to install BILLIONS. Closing it hides it on this device. */
export function InstallBar() {
  const { platform, standalone, canPrompt, prompt } = useInstall();
  const pathname = usePathname();
  const [dismissed, setDismissed] = useState(true);

  useEffect(() => {
    try {
      setDismissed(localStorage.getItem(DISMISS_KEY) === '1');
    } catch {
      setDismissed(false);
    }
  }, []);

  if (pathname === '/install' || !shouldOfferInstall({ platform, standalone, dismissed, canPrompt })) return null;

  const close = () => {
    setDismissed(true);
    try {
      localStorage.setItem(DISMISS_KEY, '1');
    } catch {
      // Private mode can block storage. The bar still closes for this visit.
    }
  };

  return (
    <>
      {/* Keeps the footer clear of the fixed bar. */}
      <div aria-hidden className="h-xxl" />
      <aside
        aria-label="Install the app"
        className="glass fixed inset-x-0 bottom-0 z-30 border-t border-hairline pb-[env(safe-area-inset-bottom)]"
      >
        <div className="mx-auto flex max-w-content items-center gap-xs px-xs py-xs sm:px-md">
          <p className="flex-1 text-body-sm text-ink">Add BILLIONS to your home screen. It opens full screen, like an app.</p>
          {canPrompt ? (
            <Button variant="primary" onClick={() => void prompt()}>
              Install app
            </Button>
          ) : (
            <Link href={`/install#${platform === 'android' ? 'android' : 'iphone'}`} className={buttonClass('primary')}>
              How to install
            </Link>
          )}
          <button
            type="button"
            onClick={close}
            aria-label="Close the install bar"
            className="flex size-lg items-center justify-center text-title-md text-body transition-colors duration-300 hover:text-ink"
          >
            <span aria-hidden>×</span>
          </button>
        </div>
      </aside>
    </>
  );
}
