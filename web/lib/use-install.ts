'use client';

import { useCallback, useEffect, useState, useSyncExternalStore } from 'react';
import { detectPlatform, isStandalone, type Platform } from './install';

/** Chrome's install event. Not in the DOM types yet. */
interface InstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

// Chrome fires beforeinstallprompt once per page load, so we keep it at module level
// where every component that needs it can read it.
let deferred: InstallPromptEvent | null = null;
let installed = false;
const listeners = new Set<() => void>();
const notify = () => listeners.forEach((l) => l());

if (typeof window !== 'undefined') {
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferred = e as InstallPromptEvent;
    notify();
  });
  window.addEventListener('appinstalled', () => {
    deferred = null;
    installed = true;
    notify();
  });
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Platform, whether the app is installed, and a function that opens Chrome's install dialog when it can. */
export function useInstall() {
  const canPrompt = useSyncExternalStore(subscribe, () => deferred !== null, () => false);
  const justInstalled = useSyncExternalStore(subscribe, () => installed, () => false);
  const [platform, setPlatform] = useState<Platform>('other');
  const [standalone, setStandalone] = useState(false);

  useEffect(() => {
    setPlatform(detectPlatform(navigator.userAgent, navigator.maxTouchPoints));
    const nav = navigator as Navigator & { standalone?: boolean };
    setStandalone(isStandalone(window.matchMedia('(display-mode: standalone)').matches, nav.standalone));
  }, []);

  const prompt = useCallback(async () => {
    if (!deferred) return false;
    const event = deferred;
    await event.prompt();
    const { outcome } = await event.userChoice;
    deferred = null;
    notify();
    return outcome === 'accepted';
  }, []);

  return { platform, standalone: standalone || justInstalled, canPrompt, prompt };
}
