'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';
import { DISMISS_KEY, shouldOfferInstall } from '@/lib/install';
import { useInstall } from '@/lib/use-install';
import { IconX } from '@tabler/icons-react';
import { LogoMark } from './logo';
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
      <div aria-hidden className="h-xl" />
      <aside
        aria-label="Install the app"
        className="fixed inset-x-0 bottom-[calc(var(--spacing-tabbar)+env(safe-area-inset-bottom))] z-30 border-t border-hairline bg-elevated lg:bottom-0 lg:pb-[env(safe-area-inset-bottom)]"
      >
        <div className="mx-auto flex max-w-content items-center gap-xs py-xxs pl-xs pr-xxxs sm:px-md">
          <LogoMark className="size-md" />
          <div className="flex min-w-0 flex-1 flex-col">
            <p className="text-title-sm text-ink">BILLIONS app</p>
            <p className="truncate text-caption">Opens full screen</p>
          </div>
          {canPrompt ? (
            <Button variant="primary" className="min-h-[40px] px-sm" onClick={() => void prompt()}>
              Install
            </Button>
          ) : (
            <Link
              href={`/install#${platform === 'android' ? 'android' : 'iphone'}`}
              className={buttonClass('primary', 'min-h-[40px] px-sm')}
            >
              Install
            </Link>
          )}
          <button
            type="button"
            onClick={close}
            aria-label="Close the install bar"
            className="flex size-lg shrink-0 items-center justify-center text-body transition-colors duration-300 hover:text-ink"
          >
            <IconX aria-hidden size={18} stroke={1.75} />
          </button>
        </div>
      </aside>
    </>
  );
}
