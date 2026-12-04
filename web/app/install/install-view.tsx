'use client';

import { INSTALL_NOTE, INSTALL_STEPS } from '@/lib/install';
import { useInstall } from '@/lib/use-install';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Panel } from '@/components/ui/panel';

const SECTIONS = [
  { id: 'iphone', key: 'ios' as const },
  { id: 'android', key: 'android' as const },
];

/** Both sets of steps, with the one for your phone first and a one-tap install where Chrome allows it. */
export function InstallView() {
  const { platform, standalone, canPrompt, prompt } = useInstall();
  const sections = platform === 'android' ? [...SECTIONS].reverse() : SECTIONS;

  return (
    <div className="flex flex-col gap-md">
      {standalone && (
        <p className="border-l-2 border-primary pl-xs text-body-md text-ink">
          You&apos;re using the installed app. There&apos;s nothing more to do.
        </p>
      )}

      {!standalone && canPrompt && (
        <div className="flex flex-wrap items-center gap-sm">
          <Button variant="primary" onClick={() => void prompt()}>
            Install app
          </Button>
          <p className="text-body-sm">Your browser can install BILLIONS in one step.</p>
        </div>
      )}

      <div className="grid grid-cols-1 gap-md md:grid-cols-2">
        {sections.map(({ id, key }) => {
          const guide = INSTALL_STEPS[key];
          return (
            <Panel
              key={id}
              id={id}
              title={guide.title}
              action={platform === key ? <Badge dot="up">Your phone</Badge> : undefined}
            >
              <div className="flex flex-col gap-sm">
                <p className="text-body-md">{guide.browser}</p>
                <ol className="flex flex-col gap-xs">
                  {guide.steps.map((step, i) => (
                    <li key={step} className="flex gap-xs">
                      <span aria-hidden className="tabular text-title-sm text-primary">
                        {String(i + 1).padStart(2, '0')}
                      </span>
                      <span className="text-body-md text-ink">{step}</span>
                    </li>
                  ))}
                </ol>
              </div>
            </Panel>
          );
        })}
      </div>

      <p className="max-w-prose text-body-sm">{INSTALL_NOTE}</p>
    </div>
  );
}
