/** Install BILLIONS on a phone: platform checks and the steps we show. Pure functions with unit tests. */

export type Platform = 'ios' | 'android' | 'other';

export const DISMISS_KEY = 'billions-install-dismissed';

/** iPadOS reports a Mac user agent, so a Mac with a touch screen counts as iOS. */
export function detectPlatform(userAgent: string, maxTouchPoints = 0): Platform {
  if (/iphone|ipad|ipod/i.test(userAgent)) return 'ios';
  if (/macintosh/i.test(userAgent) && maxTouchPoints > 1) return 'ios';
  if (/android/i.test(userAgent)) return 'android';
  return 'other';
}

/** True when the page already runs as the installed app. */
export function isStandalone(displayModeStandalone: boolean, iosStandalone?: boolean): boolean {
  return displayModeStandalone || iosStandalone === true;
}

/** Show the install bar only on a phone, outside the app, and only until you close it. */
export function shouldOfferInstall(opts: { platform: Platform; standalone: boolean; dismissed: boolean; canPrompt: boolean }) {
  if (opts.standalone || opts.dismissed) return false;
  return opts.platform === 'ios' || opts.platform === 'android' || opts.canPrompt;
}

export const INSTALL_STEPS: Record<'ios' | 'android', { title: string; browser: string; steps: string[] }> = {
  ios: {
    title: 'iPhone and iPad',
    browser: "Use Safari. iOS doesn't let a website install itself, so you add it from the Share menu.",
    steps: [
      'Open billions.observer in Safari.',
      "Tap the Share button. It's the square with an arrow pointing up.",
      'Scroll down and tap Add to Home Screen.',
      'Keep the name BILLIONS and tap Add.',
      'Open BILLIONS from your Home Screen. It opens full screen, without the Safari bar.',
    ],
  },
  android: {
    title: 'Android',
    browser: 'Use Chrome. If you see the Install app button on this page, tap it and skip to step 4.',
    steps: [
      'Open billions.observer in Chrome.',
      "Tap the menu button. It's the three dots in the top right corner.",
      'Tap Install app. On some phones it says Add to Home screen.',
      'Tap Install to confirm.',
      'Open BILLIONS from your home screen or app drawer.',
    ],
  },
};

export const INSTALL_NOTE =
  'The app is the same BILLIONS website, saved to your phone. It takes almost no space, updates on its own, and needs a connection to load market data. To remove it, delete it like any other app.';
