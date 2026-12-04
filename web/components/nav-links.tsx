'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { IconArrowsRightLeft, IconBook2, IconChartScatter, IconMathFunction, IconRobot } from '@tabler/icons-react';
import { cn } from '@/lib/utils';

/** Main sections. The header shows them on wide screens, the tab bar on phones and tablets. */
export const LINKS = [
  { href: '/outliers/swing', match: '/outliers', label: 'Outliers', icon: IconChartScatter },
  { href: '/quant', match: '/quant', label: 'Quant', icon: IconMathFunction },
  { href: '/lead-lag', match: '/lead-lag', label: 'Lead-lag', icon: IconArrowsRightLeft },
  { href: '/bot', match: '/bot', label: 'Bot', icon: IconRobot },
  { href: '/methodology', match: '/methodology', label: 'Methodology', short: 'Methods', icon: IconBook2 },
];

export function NavLinks() {
  const pathname = usePathname();
  return (
    <nav aria-label="Main" className="hidden lg:flex">
      {LINKS.map((link) => {
        const active = pathname.startsWith(link.match);
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? 'page' : undefined}
            className={cn(
              'group relative flex min-h-lg items-center whitespace-nowrap px-xs text-nav uppercase transition-colors duration-300',
              active ? 'text-ink' : 'text-body hover:text-ink',
            )}
          >
            {link.label}
            {/* Racing underline: grows from the left on hover, stays full on the current page. */}
            <span
              aria-hidden
              className={cn(
                'absolute inset-x-xs bottom-0 h-[2px] origin-left bg-primary transition-transform duration-500 ease-out',
                active ? 'scale-x-100' : 'scale-x-0 group-hover:scale-x-100',
              )}
            />
          </Link>
        );
      })}
    </nav>
  );
}
