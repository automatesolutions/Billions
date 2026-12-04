import Link from 'next/link';
import { Logo, LogoMark } from './logo';
import { NavLinks } from './nav-links';
import { TickerSearch } from './ticker-search';

export function SiteHeader() {
  return (
    <header className="glass sticky top-0 z-20 border-b border-hairline pt-[env(safe-area-inset-top)]">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-xs focus:top-xs focus:z-30 focus:bg-canvas focus:p-xs focus:text-ink"
      >
        Skip to content
      </a>
      {/* Phones: mark and search in one row; the sections live in the tab bar at the bottom. */}
      <div className="mx-auto flex min-h-nav max-w-content items-center gap-xs px-xs py-xxs sm:gap-sm sm:px-md">
        <Link href="/" aria-label="BILLIONS home" className="flex min-h-lg shrink-0 items-center">
          <span className="flex sm:hidden">
            <LogoMark className="size-lg" />
          </span>
          <span className="hidden sm:flex">
            <Logo />
          </span>
        </Link>
        <NavLinks />
        <div className="min-w-0 flex-1 sm:ml-auto sm:flex-none">
          <TickerSearch />
        </div>
      </div>
    </header>
  );
}
