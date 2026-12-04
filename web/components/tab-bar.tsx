'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { cn } from '@/lib/utils';
import { LINKS } from './nav-links';

/** App-style section tabs fixed to the bottom of a phone screen, in thumb reach. Hidden from lg up, where the header nav shows. */
export function TabBar() {
  const pathname = usePathname();
  return (
    <nav
      aria-label="Sections"
      className="fixed inset-x-0 bottom-0 z-30 border-t border-hairline bg-canvas pb-[env(safe-area-inset-bottom)] lg:hidden"
    >
      <ul className="grid h-tabbar grid-cols-5">
        {LINKS.map(({ href, match, label, short, icon: Icon }) => {
          const active = pathname.startsWith(match);
          return (
            <li key={href}>
              <Link
                href={href}
                aria-current={active ? 'page' : undefined}
                className={cn(
                  'relative flex h-full flex-col items-center justify-center gap-xxxs text-[10px] font-semibold uppercase tracking-[0.4px] transition-colors duration-300',
                  active ? 'text-ink' : 'text-body active:text-ink',
                )}
              >
                {active && <span aria-hidden className="absolute inset-x-xs top-0 h-[2px] bg-primary" />}
                <Icon aria-hidden size={22} stroke={active ? 2 : 1.5} className={active ? 'text-primary' : undefined} />
                {short ?? label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
